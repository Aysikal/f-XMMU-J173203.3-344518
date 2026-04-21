import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import emcee
import corner

from astropy.io import fits
from astropy.wcs import WCS
from astropy.nddata import Cutout2D


plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 12,
    "figure.titlesize": 18
})


df = pd.read_csv("motion_results_with_errors.csv")

df = df.sort_values("Shift/Error", ascending=False)
outlier = df.iloc[0]          # Neutron star
df_clean = df.iloc[1:]        # Reference sources

print("\nRemoved NS (used separately):")
print(outlier)

dra = df_clean["dRA (arcsec)"].values
ddec = df_clean["dDEC (arcsec)"].values
pu = df_clean["Error (arcsec)"].values

sigma = pu / np.sqrt(2)

def log_likelihood(theta):
    mu_ra, mu_dec, log_sigma_int = theta
    sigma_int = np.exp(log_sigma_int)

    sigma2 = sigma**2 + sigma_int**2

    return -0.5 * np.sum(
        (dra - mu_ra)**2 / sigma2 +
        (ddec - mu_dec)**2 / sigma2 +
        np.log(2 * np.pi * sigma2)
    )

def log_prior(theta):
    mu_ra, mu_dec, log_sigma_int = theta

    if -1 < mu_ra < 1 and -1 < mu_dec < 1 and -10 < log_sigma_int < 0:
        return 0.0
    return -np.inf

def log_probability(theta):
    lp = log_prior(theta)
    return lp + log_likelihood(theta) if np.isfinite(lp) else -np.inf

ndim = 3
nwalkers = 40

initial = np.array([0.0, 0.0, np.log(0.05)])
pos = initial + 1e-2 * np.random.randn(nwalkers, ndim)

sampler = emcee.EnsembleSampler(nwalkers, ndim, log_probability)

print("\nRunning MCMC...")
sampler.run_mcmc(pos, 10000, progress=True)

samples = sampler.get_chain(discard=1000, thin=10, flat=True)

mu_ra_samples = samples[:, 0]
mu_dec_samples = samples[:, 1]
sigma_int_samples = np.exp(samples[:, 2])

mu_ra = np.median(mu_ra_samples)
mu_dec = np.median(mu_dec_samples)

print("\n===== BULK MOTION RESULT =====")
print(f"mu_RA  = {mu_ra:.6f} ± {np.std(mu_ra_samples):.6f} arcsec")
print(f"mu_DEC = {mu_dec:.6f} ± {np.std(mu_dec_samples):.6f} arcsec")
print(f"sigma_int = {np.median(sigma_int_samples):.6f} arcsec")

# ================================
# CORNER PLOT
# ================================
corner.corner(
    np.column_stack([mu_ra_samples, mu_dec_samples, sigma_int_samples]),
    labels=[r"$\mu_{\mathrm{RA}}$ (arcsec)",
            r"$\mu_{\mathrm{Dec}}$ (arcsec)",
            r"$\sigma_{\mathrm{int}}$ (arcsec)"],
    show_titles=True,
    title_fmt=".2f",
    title_kwargs={"fontsize": 12},
    label_kwargs={"fontsize": 12},
    quantiles=[0.16, 0.5, 0.84]
)


plt.show()

# ================================
# SOURCE LIST
# ================================
sources = []
for _, row in df_clean.iterrows():
    sources.append({
        "ra_obs": row["RA_22423 (deg)"],
        "dec_obs": row["DEC_22423 (deg)"],
        "ra_pred": row["RA_9139 (deg)"] + (mu_ra / 3600),
        "dec_pred": row["DEC_9139 (deg)"] + (mu_dec / 3600),
        "pu": row["Error (arcsec)"]
    })
fits_file = r"\\wsl.localhost\Ubuntu\home\aysan\FITS files\22423\22423_filtered_03_6keV.fits"

hdul = fits.open(fits_file)
data = hdul[0].data
wcs = WCS(hdul[0].header)

scale = wcs.proj_plane_pixel_scales()[0].to("arcsec").value
cutout_size = 15

fig = plt.figure(figsize=(14, 10))
fig.suptitle("Astrometric Alignment of Reference Sources")

axes = [fig.add_subplot(2, 3, i + 1, projection=wcs) for i in range(6)]
mappable = None

for i, (ax, src) in enumerate(zip(axes, sources)):

    x_obs, y_obs = wcs.world_to_pixel_values(src["ra_obs"], src["dec_obs"])
    x_pred, y_pred = wcs.world_to_pixel_values(src["ra_pred"], src["dec_pred"])

    if not (np.isfinite(x_obs) and np.isfinite(x_pred)):
        ax.axis("off")
        continue

    cutout = Cutout2D(data, (x_obs, y_obs), cutout_size, wcs=wcs)

    im = ax.imshow(cutout.data, origin='lower', cmap='gray')

    if mappable is None:
        mappable = im

    x0, y0 = cutout.to_cutout_position((x_obs, y_obs))
    x1, y1 = cutout.to_cutout_position((x_pred, y_pred))

    ax.scatter(x0, y0, marker='x', color='red', s=100, label="Observed")
    ax.scatter(x1, y1, marker='x', color='cyan', s=100, label="Predicted")

    radius_pix = (src["pu"] / np.sqrt(2)) / scale
    circle = plt.Circle((x0, y0), radius_pix, color='red', alpha=0.25)
    ax.add_patch(circle)

    ax.set_title(f"Source {i+1}")
    ax.set_xlabel("Pixel X")
    ax.set_ylabel("Pixel Y")

# Colorbar
cbar = fig.colorbar(mappable, ax=axes, fraction=0.04, pad=0.04)
cbar.set_label("Counts")

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper right')

plt.tight_layout(rect=[0, 0, 0.95, 0.95])
plt.show()


print("\n===== NS ANALYSIS =====")

ra_out_obs = outlier["RA_22423 (deg)"]
dec_out_obs = outlier["DEC_22423 (deg)"]

ra_out_pred = outlier["RA_9139 (deg)"] + (mu_ra / 3600)
dec_out_pred = outlier["DEC_9139 (deg)"] + (mu_dec / 3600)

x_obs, y_obs = wcs.world_to_pixel_values(ra_out_obs, dec_out_obs)
x_pred, y_pred = wcs.world_to_pixel_values(ra_out_pred, dec_out_pred)

fig, ax = plt.subplots(figsize=(6, 6), subplot_kw={'projection': wcs})

cutout = Cutout2D(data, (x_obs, y_obs), cutout_size, wcs=wcs)
im = ax.imshow(cutout.data, origin='lower', cmap='gray')

x0, y0 = cutout.to_cutout_position((x_obs, y_obs))
x1, y1 = cutout.to_cutout_position((x_pred, y_pred))

ax.scatter(x0, y0, marker='x', color='red', s=150, label="Observed (2021)")
ax.scatter(x1, y1, marker='x', color='cyan', s=150, label="Predicted (No Motion)")

radius_pix = (outlier["Error (arcsec)"] / np.sqrt(2)) / scale
circle = plt.Circle((x0, y0), radius_pix, color='red', alpha=0.3)
ax.add_patch(circle)

ax.set_title("Neutron Star Proper Motion Detection")
ax.set_xlabel("Pixel X")
ax.set_ylabel("Pixel Y")

cbar = plt.colorbar(im, ax=ax)
cbar.set_label("Counts")

ax.legend()
plt.tight_layout()
plt.show()

dra_ns = (ra_out_obs - ra_out_pred) * 3600
ddec_ns = (dec_out_obs - dec_out_pred) * 3600
diff_total = np.sqrt(dra_ns**2 + ddec_ns**2)

print("\n===== NS DIFFERENCE (arcsec) =====")
print(f"dRA  = {dra_ns:.6f} arcsec")
print(f"dDEC = {ddec_ns:.6f} arcsec")
print(f"Total offset = {diff_total:.6f} arcsec")
print(f"NS positional error = {outlier['Error (arcsec)']:.6f} arcsec")
print(f"shift/error = {diff_total / outlier['Error (arcsec)']:.2f} sigma")