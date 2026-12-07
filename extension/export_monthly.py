from qef_extension import source_factors, load_shiller, O
for key in ('ff_daily', 'ff_monthly'):
    frame=source_factors(key+'.zip').join(load_shiller(),how='inner')
    frame.index.name='month'
    frame.to_csv(O/(key+'_merged.csv'))
