from astropy.table import Table
from astropy.coordinates import SkyCoord
import astropy.units as u
import numpy as np
import pandas as pd  

Table.MAX_LINES = -1
Table.MAX_WIDTH = -1

input_file = r"\\wsl.localhost\Ubuntu\home\aysan\FITS files\9139\src_9139_full.fits"
output_file = r"\\wsl.localhost\Ubuntu\home\aysan\FITS files\9139\src_9139_full_with_extra_cols.fits"

table = Table.read(input_file)

# -----------------------------
# Pointing Position for 9139 (HEADER)
# -----------------------------
RA_PNT = 263.02365535566 
DEC_PNT = -34.711668527512

# -----------------------------
# Pointing Position for 22423 (HEADER)
# -----------------------------
#RA_PNT  =  263.02337990065   
#DEC_PNT = -34.712101335230

ref_coord = SkyCoord(ra=RA_PNT * u.deg,
                     dec=DEC_PNT * u.deg)

# -----------------------------
# Separation (arcmin)  
# -----------------------------
source_coords = SkyCoord(ra=table['RA'],
                         dec=table['DEC'])

sep = source_coords.separation(ref_coord)
table['SEP_ARCMIN'] = sep.to(u.arcmin)

# -----------------------------
# Sigma (arcsec)
# -----------------------------
pos_err_deg = np.sqrt(table['RA_ERR']**2 + table['DEC_ERR']**2)

table['POS_ERR_ARCSEC'] = pos_err_deg * u.deg.to(u.arcsec)

# -----------------------------
# Kim 2007 PU (68% confidence, arcsec)
# -----------------------------
logC = np.full(len(table), np.nan)

valid = table['NET_COUNTS'] > 0
logC[valid] = np.log10(table['NET_COUNTS'][valid])

logPU = np.full(len(table), np.nan)

# Valid ranges
mask1 = (logC > 0) & (logC <= 2.1227)
mask2 = (logC > 2.1227)

# Kim 2007 (eq 12)
logPU[mask1] = (
    0.1137 * table['SEP_ARCMIN'][mask1].value
    - 0.4600 * logC[mask1]
    - 0.2398
)

logPU[mask2] = (
    0.1031 * table['SEP_ARCMIN'][mask2].value
    - 0.1945 * logC[mask2]
    - 0.8034
)

table['PU_ARCSEC'] = np.where(
    ~np.isnan(logPU),
    10**logPU,
    np.nan
)


table['PU_FLAG'] = np.where(
    np.isnan(table['PU_ARCSEC']),
    'OUT_OF_RANGE',
    'OK'
)

# -----------------------------
# Filter (significance ≥ 3)
# -----------------------------
filtered = table[table['SRC_SIGNIFICANCE'] >= 3]

# Sort descending
filtered.sort('SRC_SIGNIFICANCE')
filtered.reverse()


cols_to_print = [
    'RA', 'DEC',
    'RA_ERR', 'DEC_ERR',
    'NET_COUNTS',
    'SRC_SIGNIFICANCE',
    'SEP_ARCMIN',
    'POS_ERR_ARCSEC',
    'PU_ARCSEC',
    'PU_FLAG'
]

df = filtered[cols_to_print].to_pandas()
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)

print("\n===== FULL FILTERED TABLE =====\n")
print(df)



table.write(output_file, format='fits', overwrite=True)


csv_output = r"\\wsl.localhost\Ubuntu\home\aysan\FITS files\9139\output.csv"
df.to_csv(csv_output, index=False)

print(f"\nNew CSV file saved:\n{csv_output}")
print(f"\nNew FITS file saved:\n{output_file}")