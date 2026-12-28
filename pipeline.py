"""
Segmentation d'un glioblastome sur IRM FLAIR + T1CE (base Burdenko-GBM-Progression)
et quantification (surface en mm², volume en cm³) sur tous les examens d'un patient.

Étapes :
  1. Lecture NIfTI (en gardant l'espacement des voxels)
  2. Masque du cerveau (retrait du crâne par morphologie mathématique)
  3. Normalisation des intensités (z-score dans le cerveau)
  4. Segmentation de l'hypersignal FLAIR (œdème + tumeur), 3 méthodes comparées :
       a) seuillage par hystérésis (méthode principale)
       b) seuillage automatique d'Otsu
       c) k-means corrigé (apprend sur un échantillon, prédit sur tout le cerveau)
     + nettoyage morphologique et sélection de la lésion principale
  5. Prise de contraste T1CE (tumeur active), cherchée autour de la lésion FLAIR
  6. Quantification : volume (cm³), surface max sur une coupe axiale (mm²)
  7. Accord entre méthodes (Dice), figures par examen et courbe d'évolution

Sorties : segmentation.nii.gz (1 = hypersignal FLAIR, 2 = prise de contraste),
          cerveau.nii.gz, une figure par examen, resultats.csv, evolution.png
Dépendances : numpy, scipy, nibabel, scikit-image, scikit-learn, matplotlib

Usage :  python pipeline.py <dossier_patient> <dossier_sortie>
         avec <dossier_patient>/day_XXX/{FLAIR,T1CE}.nii.gz
"""
import sys, glob, os, csv
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from sklearn.cluster import KMeans


# ---------------------------------------------------------------- 1. lecture
def charger(path):
    img = nib.load(path)
    return img.get_fdata(dtype=np.float32), img


def trouver(dossier, nom):
    for ext in (".nii.gz", ".nii"):
        p = glob.glob(os.path.join(dossier, "**", nom + ext), recursive=True)
        if p:
            return p[0]
    raise FileNotFoundError(f"{nom} introuvable dans {dossier}")


# ---------------------------------------------------------------- 2. masque cerveau
def plus_grande_composante(mask):
    lab, n = ndi.label(mask)
    if n == 0:
        return mask
    tailles = ndi.sum(mask, lab, range(1, n + 1))
    return lab == (np.argmax(tailles) + 1)


def remplir_coupes(m):
    return np.stack([ndi.binary_fill_holes(m[:, :, z]) for z in range(m.shape[2])], axis=2)


def masque_cerveau(flair, t1ce, erosion=5):
    """Retrait du crâne simple, sans réseau de neurones, basé sur la T1CE.
    On ne suppose PAS que le cerveau est le tissu le plus clair : chez GBM-018
    la graisse du scalp est plus brillante que le cerveau en FLAIR (pas de
    suppression de graisse), ce qui faisait échouer une première version.
    On s'appuie sur l'os du crâne, sombre dans tous les examens :
      - 3 classes d'intensité (multi-Otsu) dans la tête : sombre (os, LCR),
        moyen (cerveau), clair (graisse, vaisseaux) ;
      - tissu = tout ce qui n'est pas sombre ;
      - érosion pour casser les ponts cerveau-scalp, plus grosse composante,
        dilatation, fermeture et remplissage des trous (ventricules)."""
    from skimage.filters import threshold_multiotsu
    tete = remplir_coupes(t1ce > threshold_otsu(t1ce[::2, ::2, ::2]))
    s_bas, _ = threshold_multiotsu(t1ce[tete][::4], classes=3)
    tissu = (t1ce > s_bas) & tete
    st = ndi.generate_binary_structure(3, 1)
    cerveau = plus_grande_composante(ndi.binary_erosion(tissu, st, iterations=erosion))
    cerveau = ndi.binary_dilation(cerveau, st, iterations=erosion) & tete
    cerveau = ndi.binary_closing(cerveau, st, iterations=6)
    return remplir_coupes(cerveau)


# ---------------------------------------------------------------- 3. normalisation
def zscore(img, mask):
    v = img[mask]
    lo, hi = np.percentile(v, [1, 99])
    v = v[(v > lo) & (v < hi)]          # moyenne/écart-type robustes
    return (img - v.mean()) / v.std()


# ---------------------------------------------------------------- 4. segmentation FLAIR
def nettoyer(mask, cerveau, vol_min_mm3, vox_mm3):
    st = ndi.generate_binary_structure(3, 1)
    m = ndi.binary_opening(mask & cerveau, st, iterations=1)
    lab, n = ndi.label(m)
    if n == 0:
        return m
    tailles = ndi.sum(m, lab, range(1, n + 1)) * vox_mm3
    garde = np.isin(lab, 1 + np.flatnonzero(tailles >= vol_min_mm3))
    return ndi.binary_closing(garde, st, iterations=2) & cerveau


def seg_flair_otsu(fz, cerveau):
    v = fz[cerveau]
    # Otsu sur la moitié haute de l'histogramme : sépare tissu normal / hypersignal
    s = threshold_otsu(v[v > np.median(v)])
    return fz > s, s


def seg_flair_kmeans(fz, cerveau, k=4, n_ech=200_000, seed=0):
    v = fz[cerveau].reshape(-1, 1)
    rng = np.random.default_rng(seed)
    ech = v[rng.choice(len(v), min(n_ech, len(v)), replace=False)]
    km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(ech)
    # correction du bug du test 3 : on PRÉDIT sur tous les voxels du cerveau
    lab = km.predict(v)
    plus_clair = np.argmax(km.cluster_centers_.ravel())   # les numéros sont arbitraires
    out = np.zeros(fz.shape, bool)
    out[cerveau] = lab == plus_clair
    return out


def seg_flair_hysteresis(fz, cerveau, bas=2.0, haut=4.0):
    """Seuillage par hystérésis (comme Canny) :
    - noyau = voxels très clairs (z > haut), loin du bord du cerveau,
      on garde le plus gros => la lésion ;
    - on ajoute tous les voxels z > bas CONNECTÉS à ce noyau (œdème autour).
    Le cortex normal, un peu clair en FLAIR, n'est pas relié au noyau et reste exclu."""
    from skimage.filters import apply_hysteresis_threshold
    interieur = ndi.binary_erosion(cerveau, iterations=4)   # évite les artefacts de bord
    noyau = plus_grande_composante(ndi.binary_opening((fz > haut) & interieur))
    fzs = ndi.gaussian_filter(fz, 0.7)                        # léger lissage anti-bruit
    m = apply_hysteresis_threshold(np.where(cerveau, fzs, -9), bas, haut)
    return lesion_principale(m, noyau), noyau


def lesion_principale(mask, ref):
    """Garde les composantes de 'mask' qui touchent la lésion de référence 'ref'."""
    lab, n = ndi.label(mask)
    ids = np.unique(lab[ref & mask])
    ids = ids[ids > 0]
    return np.isin(lab, ids)


# ---------------------------------------------------------------- 5. prise de contraste T1CE
def seg_t1ce(tz, cerveau, zone, k_sigma=2.5):
    return (tz > k_sigma) & zone & cerveau


# ---------------------------------------------------------------- 6. quantification
def mesures(mask, zooms):
    vox = float(np.prod(zooms[:3]))
    px = float(zooms[0] * zooms[1])
    aires = mask.sum(axis=(0, 1)) * px
    return {
        "volume_cm3": mask.sum() * vox / 1000,
        "surface_max_mm2": float(aires.max()),
        "coupe_surface_max": int(aires.argmax()),
    }


def dice(a, b):
    s = a.sum() + b.sum()
    return 2 * (a & b).sum() / s if s else 1.0


# ---------------------------------------------------------------- programme principal
def traiter_examen(dossier, sortie):
    flair, img = charger(trouver(dossier, "FLAIR"))
    t1ce, _ = charger(trouver(dossier, "T1CE"))
    zooms = img.header.get_zooms()
    vox = float(np.prod(zooms[:3]))

    cerveau = masque_cerveau(flair, t1ce)
    fz, tz = zscore(flair, cerveau), zscore(t1ce, cerveau)

    # méthode principale : hystérésis (noyau + œdème connecté)
    m_hyst, noyau = seg_flair_hysteresis(fz, cerveau)

    # méthodes de comparaison : Otsu et k-means, limitées à la même lésion
    m_otsu, seuil = seg_flair_otsu(fz, cerveau)
    m_otsu = lesion_principale(nettoyer(m_otsu, cerveau, 100, vox), noyau)
    m_km = lesion_principale(nettoyer(seg_flair_kmeans(fz, cerveau), cerveau, 100, vox), noyau)

    zone = ndi.binary_dilation(m_hyst, iterations=3)
    m_t1 = nettoyer(seg_t1ce(tz, cerveau, zone), cerveau, vol_min_mm3=20, vox_mm3=vox)

    os.makedirs(sortie, exist_ok=True)
    seg = np.zeros(flair.shape, np.uint8)
    seg[m_hyst] = 1          # hypersignal FLAIR (œdème + tumeur)
    seg[m_t1] = 2            # prise de contraste (tumeur active)
    h = img.header.copy(); h.set_data_dtype(np.uint8)
    nib.save(nib.Nifti1Image(seg, img.affine, h), os.path.join(sortie, "segmentation.nii.gz"))
    nib.save(nib.Nifti1Image(cerveau.astype(np.uint8), img.affine, h), os.path.join(sortie, "cerveau.nii.gz"))

    r = {"volume_cerveau_cm3": float(cerveau.sum() * vox / 1000),
         "seuil_otsu_z": float(seuil),
         "dice_otsu_kmeans": float(dice(m_otsu, m_km)),
         "dice_hyst_otsu": float(dice(m_hyst, m_otsu))}
    for nom, m in [("flair_hyst", m_hyst), ("flair_otsu", m_otsu),
                   ("flair_kmeans", m_km), ("t1ce", m_t1)]:
        for k, v in mesures(m, zooms).items():
            r[f"{nom}_{k}"] = float(v)
    return r, dict(flair=flair, t1ce=t1ce, cerveau=cerveau, hyst=m_hyst,
                   otsu=m_otsu, km=m_km, t1=m_t1)


# ---------------------------------------------------------------- 7. figures
def _coupe(a, z, box):
    x0, x1, y0, y1 = box
    return np.flipud(np.rot90(a[x0:x1, y0:y1, z]))   # orientation radiologique lisible


def figure_examen(m, r, titre, chemin):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    z = int(r["flair_hyst_coupe_surface_max"])
    xs, ys, _ = np.nonzero(m["cerveau"])
    box = (xs.min(), xs.max() + 1, ys.min(), ys.max() + 1)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.8))
    for a, (img, nom) in zip(ax[:2], [(m["flair"], "FLAIR"), (m["t1ce"], "T1CE")]):
        sl = _coupe(img, z, box)
        a.imshow(sl, cmap="gray", vmax=np.percentile(img[m["cerveau"]], 99.8))
        a.contour(_coupe(m["hyst"], z, box), [0.5], colors="gold", linewidths=1.2)
        a.contour(_coupe(m["t1"], z, box), [0.5], colors="red", linewidths=1.0)
        a.set_title(f"{nom} – coupe {z}"); a.axis("off")
    # comparaison des 3 méthodes sur la FLAIR
    a = ax[2]
    a.imshow(_coupe(m["flair"], z, box), cmap="gray", vmax=np.percentile(m["flair"][m["cerveau"]], 99.8))
    for k, c, ls in [("hyst", "gold", "solid"), ("otsu", "cyan", "dashed"), ("km", "magenta", "dotted")]:
        if m[k][:, :, z].any():
            a.contour(_coupe(m[k], z, box), [0.5], colors=c, linewidths=1.2, linestyles=ls)
    a.set_title("Comparaison des méthodes (FLAIR)"); a.axis("off")
    a.legend(handles=[Line2D([], [], color="gold", label="Hystérésis"),
                      Line2D([], [], color="cyan", ls="--", label="Otsu"),
                      Line2D([], [], color="magenta", ls=":", label="k-means"),
                      Line2D([], [], color="red", label="Prise de contraste T1CE")],
             loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8, frameon=False)
    fig.suptitle(f"{titre} — hypersignal FLAIR {r['flair_hyst_volume_cm3']:.1f} cm³, "
                 f"surface max {r['flair_hyst_surface_max_mm2']:.0f} mm² ; "
                 f"prise de contraste {r['t1ce_volume_cm3']:.2f} cm³")
    plt.tight_layout(); plt.savefig(chemin, dpi=110); plt.close(fig)


def figure_evolution(lignes, chemin):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    j = [l["jour"] for l in lignes]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].plot(j, [l["flair_hyst_volume_cm3"] for l in lignes], "o-", color="#c98a00", label="Hypersignal FLAIR (hystérésis)")
    ax[0].plot(j, [l["flair_otsu_volume_cm3"] for l in lignes], "s--", color="#1f9bb4", label="Hypersignal FLAIR (Otsu)")
    ax[0].plot(j, [l["t1ce_volume_cm3"] for l in lignes], "^-", color="#c0392b", label="Prise de contraste T1CE")
    ax[0].set_xlabel("Jour"); ax[0].set_ylabel("Volume (cm³)"); ax[0].set_title("Volume de la lésion")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    ax[1].plot(j, [l["flair_hyst_surface_max_mm2"] for l in lignes], "o-", color="#c98a00", label="Hypersignal FLAIR")
    ax[1].plot(j, [l["t1ce_surface_max_mm2"] for l in lignes], "^-", color="#c0392b", label="Prise de contraste T1CE")
    ax[1].set_xlabel("Jour"); ax[1].set_ylabel("Surface (mm²)"); ax[1].set_title("Surface maximale sur une coupe axiale")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(chemin, dpi=110); plt.close(fig)


if __name__ == "__main__":
    patient, sortie = sys.argv[1], sys.argv[2]
    examens = sorted(d for d in glob.glob(os.path.join(patient, "day_*")) if os.path.isdir(d))
    lignes = []
    for d in examens:
        nom = os.path.basename(d)
        jour = int(nom.split("_")[1])
        r, m = traiter_examen(d, os.path.join(sortie, nom))
        figure_examen(m, r, f"{os.path.basename(os.path.normpath(patient))} – jour {jour}",
                      os.path.join(sortie, f"{nom}.png"))
        r = {"jour": jour, **r}
        lignes.append(r)
        print(jour, {k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    with open(os.path.join(sortie, "resultats.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0]))
        w.writeheader(); w.writerows(lignes)
    figure_evolution(lignes, os.path.join(sortie, "evolution.png"))
