from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from astropy.visualization import ImageNormalize, AsinhStretch
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

max_sep = 2.0 * u.arcsec
sig_thresh = 3

img1_file = r"\\wsl.localhost\Ubuntu\home\aysan\FITS files\9139\9139_filtered_03_6keV.fits"
img2_file = r"\\wsl.localhost\Ubuntu\home\aysan\FITS files\22423\22423_filtered_03_6keV.fits"

cat1_file = r"\\wsl.localhost\Ubuntu\home\aysan\FITS files\9139\src_9139_full_with_extra_cols.fits"
cat2_file = r"\\wsl.localhost\Ubuntu\home\aysan\FITS files\22423\src_22423_full_with_extra_cols.fits"

def load_image(path):
    hdu = fits.open(path)[0]
    if hdu.data is None:
        hdu = fits.open(path)[1]
    return hdu.data, WCS(hdu.header)

img1, wcs1 = load_image(img1_file)

x_center, y_center = 4100, 4100
box_size = 4000
half = box_size // 2

def crop(image):
    x_min = int(x_center - half)
    x_max = int(x_center + half)
    y_min = int(y_center - half)
    y_max = int(y_center + half)
    return image[y_min:y_max, x_min:x_max], x_min, y_min

crop1, x_min, y_min = crop(img1)

crop1 = np.where(crop1 <= 0, 1e-6, crop1)
pos = crop1[crop1 > 0]
vmin = np.percentile(pos, 2)
vmax = np.percentile(pos, 99.7)

norm = ImageNormalize(crop1, vmin=vmin, vmax=vmax, stretch=AsinhStretch(a=0.003))

cat1_full = fits.open(cat1_file)[1].data
cat2_full = fits.open(cat2_file)[1].data

cat1 = cat1_full[cat1_full['SRC_SIGNIFICANCE'] > sig_thresh]
cat2 = cat2_full[cat2_full['SRC_SIGNIFICANCE'] > sig_thresh]

coords1 = SkyCoord(cat1['RA']*u.deg, cat1['DEC']*u.deg)
coords2 = SkyCoord(cat2['RA']*u.deg, cat2['DEC']*u.deg)

idx_12, d2d_12, _ = coords1.match_to_catalog_sky(coords2)
idx_21, d2d_21, _ = coords2.match_to_catalog_sky(coords1)

pairs = []
separations = []

for i, j in enumerate(idx_12):
    if idx_21[j] == i and d2d_12[i] < max_sep:
        pairs.append((i, j))
        separations.append(d2d_12[i].arcsec)

pairs = np.array(pairs)

coords1_match = coords1[pairs[:, 0]]
coords2_match = coords2[pairs[:, 1]]

ra1 = coords1_match.ra.deg
dec1 = coords1_match.dec.deg
ra2 = coords2_match.ra.deg
dec2 = coords2_match.dec.deg

dra = (ra2 - ra1) * 3600 * np.cos(np.deg2rad(dec1))
ddec = (dec2 - dec1) * 3600
shift = np.sqrt(dra**2 + ddec**2)

pu1 = cat1['PU_ARCSEC'][pairs[:, 0]]
pu2 = cat2['PU_ARCSEC'][pairs[:, 1]]

shift_err = np.sqrt(pu1**2 + pu2**2)

motion_sigma = shift / shift_err

table = pd.DataFrame({
    "RA_9139 (deg)": ra1,
    "DEC_9139 (deg)": dec1,
    "RA_22423 (deg)": ra2,
    "DEC_22423 (deg)": dec2,
    "dRA (arcsec)": dra,
    "dDEC (arcsec)": ddec,
    "Shift (arcsec)": shift,
    "Error (arcsec)": shift_err,
    "Shift/Error": motion_sigma
})

table = table.sort_values("Shift/Error", ascending=False)


print(table.head(10))


output_file = "motion_results_with_errors.csv"
table.to_csv(output_file, index=False)


x, y = wcs1.world_to_pixel(coords1_match)
x -= x_min
y -= y_min

plt.figure(figsize=(9, 9))
plt.imshow(crop1, origin='lower', cmap='magma', norm=norm)

plt.quiver(
    x, y,
    dra, ddec,
    angles='xy',
    scale_units='xy',
    scale=0.02,
    color='lime',
    width=0.003
)

plt.title("Relative Motion Vectors (2008 → 2021)")
plt.xlabel("X")
plt.ylabel("Y")
plt.tight_layout()
plt.show()