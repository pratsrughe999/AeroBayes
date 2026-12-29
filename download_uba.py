"""Download and audit January 2025 PM2.5 measurements for NRW background sites.
Python 3.10+, standard library only. Run from any directory.
Raw UBA JSON is retained; processed daily means are UTC and require >=18 valid hours.
"""
import csv, datetime as dt, json, math, time, urllib.parse, urllib.request, concurrent.futures
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parent
RAW=ROOT/'data/raw'
OUT=ROOT/'data/processed'
RAW.mkdir(parents=True,exist_ok=True)
OUT.mkdir(parents=True,exist_ok=True)
BASE='https://luftdaten.umweltbundesamt.de/api-proxy/'
DATE_FROM='2025-01-01'
DATE_TO='2025-02-01'
FIRST=dt.date(2025,1,1)
LAST=dt.date(2025,1,31)
CET=dt.timezone(dt.timedelta(hours=1))
UTC=dt.timezone.utc
def retrieve(path, params):
    url=BASE+path+'?'+urllib.parse.urlencode(params)
    for attempt in range(3):
        try:
            req=urllib.request.Request(url,headers={'User-Agent':'AeroBayes-research-pilot/1.0'})
            with urllib.request.urlopen(req,timeout=40) as r:
                return json.load(r)
        except Exception:
            if attempt==2: raise
            time.sleep(2*(attempt+1))
def write_json(file, data):
    file.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
def write_csv(file, rows, fields):
    with file.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader();w.writerows(rows)
def active(row):
    return (row['station active from'] is None or row['station active from']<=DATE_FROM) and (row['station active to'] is None or row['station active to']>=DATE_TO)
def main():
    common=dict(date_from=DATE_FROM,date_to=DATE_TO,time_from=1,time_to=24)
    path=RAW/'stations.json'
    stations=json.loads(path.read_text()) if path.exists() else retrieve('stations/json',common)
    write_json(path,stations)
    candidates=[]
    for vals in stations['data'].values():
        s=dict(zip(stations['indices'],vals))
        if s.get('network code')=='NW' and s.get('station type name')=='background' and active(s):
            candidates.append(s)
    print('Eligible background station candidates:',len(candidates),flush=True)
    def download(s):
        code=s['station code']; path=RAW/(code+'.json')
        try:
            r=json.loads(path.read_text()) if path.exists() else retrieve('measures/json',dict(common,station=code,component=9,scope=2))
            write_json(path,r)
            inner=r.get('data',{}).get(s['station id'],{})
            if not isinstance(inner,dict): return s,[],f'Unexpected data type: {type(inner)}'
            records=[]
            for stamp,val in inner.items():
                if not isinstance(val,list) or len(val)<4 or val[0]!=9 or val[1]!=2: continue
                p=val[2]
                if isinstance(p,bool) or not isinstance(p,(int,float)) or not math.isfinite(p) or p<0: continue
                d=dt.datetime.fromisoformat(stamp).replace(tzinfo=CET).astimezone(UTC)
                if not FIRST<=d.date()<=LAST: continue
                records.append(dict(station_code=code,timestamp_utc=d.isoformat(),pm25_ug_m3=p))
            return s,records,None
        except Exception as e: return s,[],repr(e)
    out=[]; audit=[]; meta=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for s,records,error in pool.map(download,candidates):
            code=s['station code']
            print(code,len(records),error or '',flush=True)
            out.extend(records)
            audit.append(dict(station_code=code,valid_hourly_records=len(records),fetch_error=error or ''))
            if records:
                meta.append(dict(station_code=code,station_name=s['station name'],city=s['station city'],latitude=s['station latitude'],longitude=s['station longitude'],station_type=s['station type name'],station_setting=s['station setting name']))
    out.sort(key=lambda r:(r['station_code'],r['timestamp_utc']))
    byday=defaultdict(list)
    for r in out:
        byday[r['station_code'],r['timestamp_utc'][:10]].append(r['pm25_ug_m3'])
    daily=[]
    for (code,date),values in sorted(byday.items()):
        if len(values)>=18:
            daily.append(dict(station_code=code,date_utc=date,pm25_mean_ug_m3=round(sum(values)/len(values),6),valid_hours=len(values)))
    write_csv(OUT/'hourly_pm25.csv',out,['station_code','timestamp_utc','pm25_ug_m3'])
    write_csv(OUT/'daily_pm25.csv',daily,['station_code','date_utc','pm25_mean_ug_m3','valid_hours'])
    write_csv(OUT/'station_metadata.csv',meta,['station_code','station_name','city','latitude','longitude','station_type','station_setting'])
    write_csv(OUT/'station_audit.csv',audit,['station_code','valid_hourly_records','fetch_error'])
    result=dict(candidate_stations=len(candidates),stations_with_hourly_data=len(meta),hourly_records=len(out),eligible_daily_records=len(daily),stations_with_daily_data=len({r['station_code'] for r in daily}),failed_requests=[a for a in audit if a['fetch_error']],utc_period=[str(FIRST),str(LAST)],daily_coverage_rule='>=18 valid hourly records; preliminary screening of numeric nonnegative values only')
    write_json(OUT/'summary.json',result)
    print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__': main()
