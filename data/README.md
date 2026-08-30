# Ephemeris pickles

`stk_hpop_5s_prepared_d1/event_*_data_all.pkl` — NumPy `float` array `(N, 2881, 6)`:

- `[:,:,:3]` position (km)
- `[:,:,3:]` velocity (km/s)
- 5 s sampling, window 04:00–08:00 UTC (`t0` / `t1` in the sibling `*_meta.json`)
- `norad_ids` is the node order (do not assume 163 columns line up across events; 2024-10-07 is missing NORAD 53148 and 53271)

`stk_hpop_5s_prepared/` is a multi-day 04:00–08:00 concatenation used by pairwise / AdvCAT scripts.

`pairwise_labels/` and `../STK_reference_dataset/labels/` are STK AdvCAT-derived close-approach tables, not model inputs.
