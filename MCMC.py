import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import emcee
import corner

from astropy.io import fits
from astropy.wcs import WCS
from astropy.nddata import Cutout2D

df = pd.read_csv("motion_results_with_errors.csv")

# Remove NS
df = df.sort_values("Shift/Error", ascending=False)
outlier = df.iloc[0]
df_clean = df.iloc[1:]

print("\nRemoved Outlier:")
print(outlier)


dra = df_clean["dRA (arcsec)"].values
ddec = df_clean["dDEC (arcsec)"].values
pu = df_clean["Error (arcsec)"].values

sigma = pu / np.sqrt(2)


# -------------------------------
# LIKELIHOOD + PRIOR
# -------------------------------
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

chain = sampler.get_chain()

labels = ["mu_RA", "mu_DEC", "log_sigma_int"]

fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)

for i in range(3):
    axes[i].plot(chain[:, :, i], alpha=0.3)
    axes[i].set_ylabel(labels[i])

axes[-1].set_xlabel("Step")
plt.suptitle("Walker Traces")
plt.tight_layout()
plt.show()

samples = sampler.get_chain(discard=1000, thin=10, flat=True)

mu_ra_samples = samples[:, 0]
mu_dec_samples = samples[:, 1]
sigma_int_samples = np.exp(samples[:, 2])


print("\n===== BULK MOTION RESULT =====")
print(f"mu_RA  = {np.median(mu_ra_samples):.6f} ± {np.std(mu_ra_samples):.6f} arcsec")
print(f"mu_DEC = {np.median(mu_dec_samples):.6f} ± {np.std(mu_dec_samples):.6f} arcsec")
print(f"sigma_int = {np.median(sigma_int_samples):.6f} ± {np.std(sigma_int_samples):.6f} arcsec")


corner.corner(
    np.column_stack([mu_ra_samples, mu_dec_samples, sigma_int_samples]),
    labels=[r"$\mu_{RA}$", r"$\mu_{DEC}$", r"$\sigma_{int}$"],
    show_titles=True
)
plt.show()

mu_ra = np.median(mu_ra_samples)
mu_dec = np.median(mu_dec_samples)

print("\nMCMC SHIFT:")
print("mu_ra  =", mu_ra, "arcsec")
print("mu_dec =", mu_dec, "arcsec")


def build_sources(df, mu_ra, mu_dec):
    sources = []
    for _, row in df.iterrows():
        sources.append({
            "ra_obs": row["RA_22423 (deg)"],
            "dec_obs": row["DEC_22423 (deg)"],
            "ra_pred": row["RA_9139 (deg)"] + (mu_ra / 3600),
            "dec_pred": row["DEC_9139 (deg)"] + (mu_dec / 3600),
            "pu": row["Error (arcsec)"]
        })
    return sources


sources = build_sources(df_clean, mu_ra, mu_dec)

fits_file = r"\\wsl.localhost\Ubuntu\home\aysan\FITS files\22423\22423_filtered_03_6keV.fits"

hdul = fits.open(fits_file)
data = hdul[0].data
wcs = WCS(hdul[0].header)

scale = wcs.proj_plane_pixel_scales()[0].to("arcsec").value
cutout_size = 15


def plot_cutouts(sources, data, wcs, scale, cutout_size):
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), subplot_kw={'projection': wcs})
    axes = axes.flatten()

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

        ax.scatter(x0, y0, marker='x', color='red', s=80, label="Observed")
        ax.scatter(x1, y1, marker='x', color='blue', s=80, label="Predicted")

        radius_pix = (src["pu"] / np.sqrt(2)) / scale

        circle = plt.Circle((x0, y0), radius_pix, color='red', alpha=0.25)
        ax.add_patch(circle)

        ax.set_title(f"Source {i+1}")
        ax.legend(fontsize=8)

    
    for j in range(len(sources), len(axes)):
        axes[j].axis("off")

    cbar = fig.colorbar(mappable, ax=axes, orientation="vertical", fraction=0.05, pad=0.1)
    cbar.set_label("Counts / Intensity")
    plt.show()

plot_cutouts(sources, data, wcs, scale, cutout_size)