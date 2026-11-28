"""Make a compact CSV from the Vienna scanner file for the handover replay.
Usage: python prep_vienna.py <scanner_data_lte.parquet|.csv> [out=vienna_scanner_compact.csv.gz]
Keeps: operator, channel_number, timestamp, latitude, longitude, pci, rsrp_dbm. Prints the schema so mismatched column names can be fixed.
Needs: pandas (+ pyarrow for parquet)."""
import sys, pandas as pd
src = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else 'vienna_scanner_compact.csv.gz'
d = pd.read_parquet(src) if src.endswith(('.parquet', '.pq')) else pd.read_csv(src, low_memory=False)
print('rows', len(d)); print(d.dtypes.to_string()); print(d.head(3).T.to_string())
pick = lambda *c: next((x for x in c if x in d.columns), None)
cols = {'operator': pick('operator'), 'channel_number': pick('channel_number', 'earfcn', 'arfcn'), 'timestamp': pick('timestamp', 'time'), 'latitude': pick('latitude', 'lat'),
        'longitude': pick('longitude', 'lon', 'lng'), 'pci': pick('pci'), 'rsrp_dbm': pick('rsrp_dbm', 'rsrp')}
miss = [k for k, v in cols.items() if v is None]
if miss: sys.exit(f'Could not find columns for {miss}; send me the schema printed above.')
o = d[list(cols.values())].copy(); o.columns = list(cols.keys()); o = o.dropna(subset=['timestamp', 'pci', 'rsrp_dbm'])
o.to_csv(out, index=False); print('wrote', out, len(o), 'rows')
