import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.collections import LineCollection
import matplotlib.colors as mcolors
from astropy.io import fits
from astropy.wcs import WCS
from astropy.visualization import ImageNormalize, AsinhStretch, PercentileInterval
from scipy.spatial.distance import cdist


fits_file = r"\\wsl.localhost\Ubuntu\home\aysan\FITS files\9139\9139_filtered_03_6keV.fits"

hdul = fits.open(fits_file)
data = hdul[0].data
wcs = WCS(hdul[0].header)
hdul.close()


ra_pagb = 263.020319 
dec_pagb = -34.758715

ra_ns = 263.014136
dec_ns = -34.754654

pmra_pagb = 1.247          # mas/yr
pmdec_pagb = -3.632        # mas/yr

dRA_arcsec = -0.106960
dDEC_arcsec = 0.272060
years_ns = 13


pmra_pagb_err = 0.047
pmdec_pagb_err = 0.033

dRA_err_arcsec = 0.122146
dDEC_err_arcsec = 0.122657

mas_to_deg = 1 / (1000 * 3600)

pmra_pagb_deg = pmra_pagb * mas_to_deg / np.cos(np.deg2rad(dec_pagb))
pmdec_pagb_deg = pmdec_pagb * mas_to_deg

pmra_pagb_err_deg = pmra_pagb_err * mas_to_deg / np.cos(np.deg2rad(dec_pagb))
pmdec_pagb_err_deg = pmdec_pagb_err * mas_to_deg

pmra_ns_deg = (dRA_arcsec / years_ns) / 3600 / np.cos(np.deg2rad(dec_ns))
pmdec_ns_deg = (dDEC_arcsec / years_ns) / 3600

pmra_ns_err_deg = (dRA_err_arcsec / years_ns) / 3600 / np.cos(np.deg2rad(dec_ns))
pmdec_ns_err_deg = (dDEC_err_arcsec / years_ns) / 3600


x_pagb, y_pagb = wcs.world_to_pixel_values(ra_pagb, dec_pagb)
x_ns, y_ns = wcs.world_to_pixel_values(ra_ns, dec_ns)


data_masked = np.ma.masked_less_equal(data, 0)

cmap_img = matplotlib.colormaps['cool'].copy()
cmap_img.set_bad('black')

norm_img = ImageNormalize(
    data_masked,
    interval=PercentileInterval(99.5),
    stretch=AsinhStretch()
)

fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(111, projection=wcs)

ax.imshow(
    data_masked,
    origin='lower',
    cmap=cmap_img,
    norm=norm_img
)


t_min = -10000
t_max = 10000
n_steps = 400

times = np.linspace(t_min, t_max, n_steps)


def monte_carlo_tracks(ra0, dec0, pmra, pmdec, 
                      pmra_err, pmdec_err, n_samples=1000):

    samples = []

    for _ in range(n_samples):
        pmra_s = np.random.normal(pmra, pmra_err)
        pmdec_s = np.random.normal(pmdec, pmdec_err)

        ra_s = ra0 + pmra_s * times
        dec_s = dec0 + pmdec_s * times

        x_s, y_s = wcs.world_to_pixel_values(ra_s, dec_s)

        samples.append((x_s, y_s))

    return samples

# -------------------------------------------------
# MC  CLOUDS
# -------------------------------------------------

pagb_samples = monte_carlo_tracks(
    ra_pagb, dec_pagb,
    pmra_pagb_deg, pmdec_pagb_deg,
    pmra_pagb_err_deg, pmdec_pagb_err_deg,
    n_samples=1000
)

ns_samples = monte_carlo_tracks(
    ra_ns, dec_ns,
    pmra_ns_deg, pmdec_ns_deg,
    pmra_ns_err_deg, pmdec_ns_err_deg,
    n_samples=1000
)

# -------------------------------------------------
# OBJECT TRAJECTORIES 
# -------------------------------------------------

def make_segments(x, y):
    pts = np.array([x, y]).T.reshape(-1, 1, 2)
    return np.concatenate([pts[:-1], pts[1:]], axis=1)

x_pagb_c = np.array([s[0] for s in pagb_samples]).mean(axis=0)
y_pagb_c = np.array([s[1] for s in pagb_samples]).mean(axis=0)

x_ns_c = np.array([s[0] for s in ns_samples]).mean(axis=0)
y_ns_c = np.array([s[1] for s in ns_samples]).mean(axis=0)

seg_pagb = make_segments(x_pagb_c, y_pagb_c)
seg_ns = make_segments(x_ns_c, y_ns_c)

norm_time = mcolors.TwoSlopeNorm(vmin=t_min, vcenter=0, vmax=t_max)
cmap_time = matplotlib.colormaps['bwr_r']

lc_pagb = LineCollection(seg_pagb, cmap=cmap_time, norm=norm_time,
                         linestyle=(0, (6, 4)), linewidth=2)
lc_ns = LineCollection(seg_ns, cmap=cmap_time, norm=norm_time,
                       linestyle=(0, (2, 2)), linewidth=2)

lc_pagb.set_array(times)
lc_ns.set_array(times)

ax.add_collection(lc_pagb)
ax.add_collection(lc_ns)


for x_s, y_s in pagb_samples:
    ax.plot(x_s, y_s, color='red', alpha=0.00, linewidth=0.8)

for x_s, y_s in ns_samples:
    ax.plot(x_s, y_s, color='yellow', alpha=0.00, linewidth=0.9)


ax.scatter(x_pagb, y_pagb, s=50, color='white', edgecolor='black', zorder=6, label='Post-AGB')
ax.scatter(x_ns, y_ns, s=50, color='yellow', edgecolor='black', zorder=6, label='Neutron Star')


cbar = fig.colorbar(lc_ns, ax=ax)
cbar.set_label("Time (years)")


ax.set_xlabel("RA", fontsize=12)
ax.set_ylabel("DEC", fontsize=12)
ax.set_title("Neutron Star and PAGB Trajectories", fontsize=14)
ax.legend()
plt.show()


def compute_fan_sigma(samples, times):
    n_times = len(times)

    sigma_1_x, sigma_2_x, sigma_3_x = [], [], []
    sigma_1_y, sigma_2_y, sigma_3_y = [], [], []

    for i in range(n_times):
        xs = np.array([s[0][i] for s in samples])
        ys = np.array([s[1][i] for s in samples])

        mu_x, std_x = np.mean(xs), np.std(xs)
        mu_y, std_y = np.mean(ys), np.std(ys)

        sigma_1_x.append((mu_x - std_x, mu_x + std_x))
        sigma_2_x.append((mu_x - 2*std_x, mu_x + 2*std_x))
        sigma_3_x.append((mu_x - 3*std_x, mu_x + 3*std_x))

        sigma_1_y.append((mu_y - std_y, mu_y + std_y))
        sigma_2_y.append((mu_y - 2*std_y, mu_y + 2*std_y))
        sigma_3_y.append((mu_y - 3*std_y, mu_y + 3*std_y))

    return (
        np.array(sigma_1_x), np.array(sigma_2_x), np.array(sigma_3_x),
        np.array(sigma_1_y), np.array(sigma_2_y), np.array(sigma_3_y)
    )


def plot_fan(ax, times, sigma_1, sigma_2, sigma_3, title):
    center = (sigma_1[:, 0] + sigma_1[:, 1]) / 2

    ax.fill_between(times, sigma_3[:, 0], sigma_3[:, 1], alpha=0.2, label="3σ")
    ax.fill_between(times, sigma_2[:, 0], sigma_2[:, 1], alpha=0.4, label="2σ")
    ax.fill_between(times, sigma_1[:, 0], sigma_1[:, 1], alpha=0.6, label="1σ")

    ax.plot(times, center, color='black', linewidth=1)

    ax.set_title(title)
    ax.set_xlabel("Time")
    ax.set_ylabel("Value")
    ax.legend()


fig, axes = plt.subplots(2, 2, figsize=(12, 8))

s1x, s2x, s3x, s1y, s2y, s3y = compute_fan_sigma(pagb_samples, times)

plot_fan(axes[0, 0], times, s1x, s2x, s3x, "Post-AGB RA (fan)")
plot_fan(axes[1, 0], times, s1y, s2y, s3y, "Post-AGB DEC (fan)")

s1x, s2x, s3x, s1y, s2y, s3y = compute_fan_sigma(ns_samples, times)

plot_fan(axes[0, 1], times, s1x, s2x, s3x, "NS RA (fan)")
plot_fan(axes[1, 1], times, s1y, s2y, s3y, "NS DEC (fan)")


plt.tight_layout()
plt.show()



def compute_separation_distribution_full(pagb_samples, ns_samples, times):
    n_times = len(times)

    min_sep = []
    median_sep = []
    p16_sep = []
    p84_sep = []

    for i in range(n_times):
        x_p = np.array([s[0][i] for s in pagb_samples])
        y_p = np.array([s[1][i] for s in pagb_samples])

        x_n = np.array([s[0][i] for s in ns_samples])
        y_n = np.array([s[1][i] for s in ns_samples])

        coords_p = np.column_stack((x_p, y_p))
        coords_n = np.column_stack((x_n, y_n))
        dists = cdist(coords_p, coords_n)

        dists_flat = dists.flatten()

        min_sep.append(np.min(dists_flat))
        median_sep.append(np.median(dists_flat))
        p16_sep.append(np.percentile(dists_flat, 16))
        p84_sep.append(np.percentile(dists_flat, 84))

    return (
        np.array(min_sep),
        np.array(median_sep),
        np.array(p16_sep),
        np.array(p84_sep)
    )


min_sep, median_sep, p16_sep, p84_sep = compute_separation_distribution_full(
    pagb_samples, ns_samples, times
)


idx_best = np.argmin(median_sep)
t_best = times[idx_best]

print("\n--- CLOSEST APPROACH ---")
print(f"Time: {t_best:.2f} years")
print(f"Median separation: {median_sep[idx_best]:.4f} pixels")
print(f"Minimum possible separation: {np.min(min_sep):.4f} pixels")


# Threshold
threshold = 1.0  # pixel

intersect_times = times[min_sep < threshold]

print("\n--- INTERSECTION TEST ---")
if len(intersect_times) > 0:
    print(f"Possible intersection around t ≈ {intersect_times[0]:.2f} years")
else:
    print("No intersection within threshold")

sigma = (p84_sep - p16_sep) / 2
z_score = median_sep / sigma

possible_overlap = z_score < 1 
if np.any(possible_overlap):
    print("Consistent with intersection within ~1σ at times:")
    print(times[possible_overlap])
else:
    print("No statistically significant overlap")


plt.figure(figsize=(8, 5))

plt.plot(times, median_sep, label="Median separation")
plt.fill_between(times, p16_sep, p84_sep, alpha=0.3, label="1σ range")

plt.plot(times, min_sep, linestyle='--', label="Minimum separation")

plt.axhline(0, linestyle='--')

plt.xlabel("Time (years)")
plt.ylabel("Separation (pixels)")
plt.title("Closest Approach Between PAGB and Neutron Star")
plt.legend()

plt.tight_layout()
plt.show()

# -------------------------------------------------
# PROBABILITY OF CLOSE ENCOUNTER
# -------------------------------------------------

threshold = 1.0  # pixels

prob_close = []

for i in range(len(times)):
    x_p = np.array([s[0][i] for s in pagb_samples])
    y_p = np.array([s[1][i] for s in pagb_samples])

    x_n = np.array([s[0][i] for s in ns_samples])
    y_n = np.array([s[1][i] for s in ns_samples])

    coords_p = np.column_stack((x_p, y_p))
    coords_n = np.column_stack((x_n, y_n))

    dists = cdist(coords_p, coords_n)

    frac = np.sum(dists < threshold) / dists.size
    prob_close.append(frac)

prob_close = np.array(prob_close)

idx = np.argmax(prob_close)

print("\n--- PROBABILITY RESULT ---")
print(f"Max probability of close encounter: {prob_close[idx]:.6f}")
print(f"At time: {times[idx]:.2f} years")



# Time of max probability
t_idx = np.argmax(prob_close)
t_val = times[t_idx]

print(f"\nVisualizing intersections at t = {t_val:.2f} years")

# Extract positions at that time
x_p = np.array([s[0][t_idx] for s in pagb_samples])
y_p = np.array([s[1][t_idx] for s in pagb_samples])

x_n = np.array([s[0][t_idx] for s in ns_samples])
y_n = np.array([s[1][t_idx] for s in ns_samples])

coords_p = np.column_stack((x_p, y_p))
coords_n = np.column_stack((x_n, y_n))

dists = cdist(coords_p, coords_n)

# Find intersecting pairs
pairs = np.where(dists < threshold)


fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(111, projection=wcs)

ax.imshow(data_masked, origin='lower', cmap=cmap_img, norm=norm_img)


for x_s, y_s in pagb_samples:
    ax.plot(x_s, y_s, color='red', alpha=0.00)

for x_s, y_s in ns_samples:
    ax.plot(x_s, y_s, color='yellow', alpha=0.00)


for i, j in zip(*pairs):
    x_p_track, y_p_track = pagb_samples[i]
    x_n_track, y_n_track = ns_samples[j]

    ax.plot(x_p_track, y_p_track, color='red', linewidth=1.5)
    ax.plot(x_n_track, y_n_track, color='yellow', linewidth=1.5)

    
    ax.scatter(
        (x_p_track[t_idx] + x_n_track[t_idx]) / 2,
        (y_p_track[t_idx] + y_n_track[t_idx]) / 2,
        color='white', s=20, zorder=10
    )

ax.set_title(f"Intersecting Trajectories at t ≈ {t_val:.0f} yr")
ax.set_xlabel("RA")
ax.set_ylabel("DEC")

plt.tight_layout()
plt.show()