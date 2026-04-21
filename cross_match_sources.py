from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from astropy.visualization import ImageNormalize, AsinhStretch
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np

MAX_SEP = 1 * u.arcsec   
BOX_SIZE = 4000
X_CENTER = 4100
Y_CENTER = 4100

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
img2, wcs2 = load_image(img2_file)

def crop_image(image):
    half = BOX_SIZE // 2
    x_min = int(X_CENTER - half)
    x_max = int(X_CENTER + half)
    y_min = int(Y_CENTER - half)
    y_max = int(Y_CENTER + half)
    return image[y_min:y_max, x_min:x_max], x_min, y_min

crop1, x1_min, y1_min = crop_image(img1)
crop2, x2_min, y2_min = crop_image(img2)

def get_norm(image):
    image = np.where(image <= 0, 1e-6, image)
    pos = image[image > 0]
    vmin = np.percentile(pos, 2)
    vmax = np.percentile(pos, 99.7)
    return ImageNormalize(image, vmin=vmin, vmax=vmax,
                          stretch=AsinhStretch(a=0.003))

norm1 = get_norm(crop1)
norm2 = get_norm(crop2)

cat1_full = fits.open(cat1_file)[1].data
cat2_full = fits.open(cat2_file)[1].data

# Apply significance cut (SRC_SIGNIFICANCE > 3)
sig_thresh = 3

cat1 = cat1_full[cat1_full['SRC_SIGNIFICANCE'] > sig_thresh]
cat2 = cat2_full[cat2_full['SRC_SIGNIFICANCE'] > sig_thresh]

# Build coordinates AFTER filtering
coords1 = SkyCoord(cat1['RA'] * u.deg, cat1['DEC'] * u.deg)
coords2 = SkyCoord(cat2['RA'] * u.deg, cat2['DEC'] * u.deg)

idx, d2d, _ = coords1.match_to_catalog_sky(coords2)

matches = d2d < MAX_SEP

coords1_match = coords1[matches]
coords2_match = coords2[idx[matches]]
coords1_unmatch = coords1[~matches]

# ==========================================
# world-to-pixel CONVERSION
# ==========================================
def world_to_pixel(coords, wcs, x_min, y_min):
    x, y = wcs.world_to_pixel(coords)
    return x - x_min, y - y_min

x1_match, y1_match = world_to_pixel(coords1_match, wcs1, x1_min, y1_min)
x1_unmatch, y1_unmatch = world_to_pixel(coords1_unmatch, wcs1, x1_min, y1_min)

x2_match, y2_match = world_to_pixel(coords2_match, wcs2, x2_min, y2_min)


plt.figure(figsize=(9, 9))

img = plt.imshow(crop1, origin='lower', cmap='magma', norm=norm1)

plt.scatter(x1_match, y1_match,
            s=10, edgecolor='lime', facecolor='none',
            linewidth=1.5, label='Matched')

plt.scatter(x1_unmatch, y1_unmatch,
            s=5, edgecolor='red', facecolor='none',
            linewidth=1.0, label='Unmatched')

plt.colorbar(img, label="Counts (asinh stretched)")
plt.legend()
plt.title(f"Cross-Match (max_sep = {MAX_SEP})")
plt.xlabel("X (pixels)")
plt.ylabel("Y (pixels)")

plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(14, 7))

im1 = axes[0].imshow(crop1, origin='lower', cmap='magma', norm=norm1)
axes[0].scatter(x1_match, y1_match, s=10,
                edgecolor='lime', facecolor='none', linewidth=1.5)
axes[0].set_title("9139 (Matched)")
axes[0].set_xlabel("X")
axes[0].set_ylabel("Y")

im2 = axes[1].imshow(crop2, origin='lower', cmap='magma', norm=norm2)
axes[1].scatter(x2_match, y2_match, s=10,
                edgecolor='lime', facecolor='none', linewidth=1.5)
axes[1].set_title("22423 (Matched)")
axes[1].set_xlabel("X")
axes[1].set_ylabel("Y")

fig.colorbar(im1, ax=axes[0])
fig.colorbar(im2, ax=axes[1])

plt.tight_layout()
plt.show()

print(f"Total sources (cat1): {len(cat1)}")
print(f"Matched: {np.sum(matches)}")
print(f"Unmatched: {np.sum(~matches)}")