"""Download daily-mean ERA5 "state" variables for the regime work (docs/PLAN_BEYOND_PCA.md, step 2) and pack them.

CDS datasets reanalysis-era5-{pressure,single}-levels at 00, 06, 12, 18 UTC (daily mean computed in `build`, the
same definition as the CDS daily-statistics product with 6-hourly frequency, whose year-long requests exceed the
CDS cost limit), 1 deg grid, domain 12N-35S, 85W-30W (the Amazon target box plus margins). One request per year (single levels) or
quarter (pressure levels; CDS cost limit 60000 vs 51840 per quarter), sequential per dataset (CDS caps queued requests);
existing files are skipped, failed requests retried, so the script can be re-run until complete.
Credentials: ~/.cdsapirc key; the URL is set here (the file may still point at the retired cds-beta host).

    .venv/bin/python scripts/download_state_era5.py download [--workers 1] [--years 1980 2025]
    .venv/bin/python scripts/download_state_era5.py build     # -> ../data/era5_state/state_1deg.npz
"""
import argparse, glob, os, time, zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = '../data/era5_state'
AREA = [12, -85, -35, -30]
COMMON = dict(product_type=['reanalysis'], time=['00:00', '06:00', '12:00', '18:00'], area=AREA, grid=[1.0, 1.0],
              data_format='netcdf', download_format='unarchived', day=[f'{d:02d}' for d in range(1, 32)])
YEAR = [list(range(1, 13))]
QUARTERS = [list(range(m, m + 3)) for m in (1, 4, 7, 10)]
DATASETS = {
    'pl': ('reanalysis-era5-pressure-levels',
           dict(variable=['geopotential', 'u_component_of_wind', 'v_component_of_wind', 'specific_humidity'],
                pressure_level=['200', '500', '850']), QUARTERS),
    'sl': ('reanalysis-era5-single-levels',
           dict(variable=['mean_sea_level_pressure', 'vertical_integral_of_eastward_water_vapour_flux',
                          'vertical_integral_of_northward_water_vapour_flux', 'vertically_integrated_moisture_divergence',
                          'top_net_thermal_radiation', 'volumetric_soil_water_layer_1']), YEAR),
}


def fetch(key, year, ci, tries=5):
    import cdsapi
    name, req, chunks = DATASETS[key]
    tag = f'{key}_{year}' + (f'_c{ci}' if len(chunks) > 1 else '')
    out_dir = f'{ROOT}/raw/{tag}'
    if os.path.isdir(out_dir) and glob.glob(f'{out_dir}/*.nc'):
        return f'skip {tag}'
    os.makedirs(f'{ROOT}/raw', exist_ok=True)
    tmp = f'{ROOT}/raw/{tag}.zip.part'
    req = dict(req, month=[f'{m:02d}' for m in chunks[ci]])
    for i in range(tries):
        try:
            c = cdsapi.Client(url='https://cds.climate.copernicus.eu/api', quiet=True)
            t = time.time()
            c.retrieve(name, dict(COMMON, year=str(year), **req)).download(tmp)
            if zipfile.is_zipfile(tmp):
                with zipfile.ZipFile(tmp) as z:
                    z.extractall(out_dir + '.tmp')
            else:
                os.makedirs(out_dir + '.tmp', exist_ok=True); os.replace(tmp, f'{out_dir}.tmp/{key}.nc')
            os.replace(out_dir + '.tmp', out_dir)
            if os.path.exists(tmp): os.remove(tmp)
            return f'ok {tag} ({time.time() - t:.0f} s)'
        except Exception as e:  # noqa: BLE001 (CDS errors are varied; retry with back-off)
            print(f'retry {tag} [{i + 1}/{tries}]: {type(e).__name__}: {str(e)[:500]}', flush=True)
            time.sleep(60 * (i + 1))
    return f'FAILED {tag}'


def download(years, workers):
    """CDS caps queued requests per dataset and asks for sequential requests: `workers` sequential streams per dataset."""
    def run(key, ys):
        for y in ys:
            for ci in range(len(DATASETS[key][2])):
                print(fetch(key, y, ci), flush=True)
    with ThreadPoolExecutor(len(DATASETS) * workers) as ex:
        futs = [ex.submit(run, k, years[i::workers]) for k in DATASETS for i in range(workers)]
        for f in as_completed(futs):
            f.result()


def build():
    """Pack all years into one float32 npz: X (T, C, H, W), channel names, days, lat, lon."""
    import numpy as np, xarray as xr
    chans, arrays, days = [], None, None
    per_var = {}
    for d in sorted(x for x in glob.glob(f'{ROOT}/raw/*_[0-9][0-9][0-9][0-9]*') if os.path.isdir(x) and not x.endswith('.tmp')):
        for f in sorted(glob.glob(f'{d}/*.nc')):
            ds = xr.open_dataset(f)
            tname = 'valid_time' if 'valid_time' in ds.dims else 'time'
            for v in ds.data_vars:
                da = ds[v]
                da = da.resample({tname: '1D'}).mean()          # daily mean of the 4 synoptic times
                if 'pressure_level' in da.dims:
                    for p in da.pressure_level.values:
                        per_var.setdefault(f'{v}{int(p)}', []).append(da.sel(pressure_level=p).drop_vars('pressure_level', errors='ignore'))
                else:
                    per_var.setdefault(v, []).append(da)
    names = sorted(per_var)
    stacks = []
    for n in names:
        da = xr.concat(per_var[n], dim='valid_time' if 'valid_time' in per_var[n][0].dims else 'time').sortby(
            'valid_time' if 'valid_time' in per_var[n][0].dims else 'time')
        tdim = 'valid_time' if 'valid_time' in da.dims else 'time'
        da = da.isel({tdim: ~da.get_index(tdim).duplicated()})
        if days is None:
            days = da[tdim].values; lat = da.latitude.values; lon = da.longitude.values
        assert (da[tdim].values == days).all(), n
        stacks.append(da.values.astype('float32'))
    X = np.stack(stacks, 1)
    np.savez(f'{ROOT}/state_1deg.npz', X=X, names=np.array(names), days=days, lat=lat, lon=lon)
    print('saved', X.shape, names, str(days[0])[:10], str(days[-1])[:10],
          'NaN share', float(np.isnan(X).mean()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=('download', 'build'))
    ap.add_argument('--workers', type=int, default=1, help='parallel requests per dataset')
    ap.add_argument('--years', type=int, nargs=2, default=(1980, 2025))
    a = ap.parse_args()
    if a.step == 'download':
        download(list(range(a.years[0], a.years[1] + 1)), a.workers)
    else:
        build()
