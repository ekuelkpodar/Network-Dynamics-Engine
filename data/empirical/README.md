# Empirical data

## `cdc_covid_weekly_wa.csv`

* **What:** weekly new and cumulative COVID-19 cases and deaths for Washington State,
  weeks ending 2020-01-22 to 2023-05-10 (173 rows), unchanged as served by the API.
* **Source:** CDC, *Weekly United States COVID-19 Cases and Deaths by State - ARCHIVED*,
  data.cdc.gov dataset `pwn4-m3yp`
  (https://data.cdc.gov/Case-Surveillance/Weekly-United-States-COVID-19-Cases-and-Deaths-by-/pwn4-m3yp).
  Downloaded 2026-12-16 from
  `https://data.cdc.gov/resource/pwn4-m3yp.csv?state=WA&$order=end_date&$limit=1000`.
* **SHA-256:** `da071b97001003cec8e321dd53a93afb5e14055619d6888411df59c64d168876`
  (checked by `usde.benchmarks.empirical` before use).
* **Licence:** Public Domain U.S. Government (`USGOV_WORKS`), as stated in the dataset's
  own metadata at `https://data.cdc.gov/api/views/pwn4-m3yp.json`; terms at
  https://www.usa.gov/government-works.
* **Credit:** CDC COVID-19 Response. Use of these data does not imply endorsement by CDC
  or the U.S. Government. The data are available free of charge on data.cdc.gov.
* **Caveats:** the series is archived (discontinued 2023-05-11). Counts are compiled from
  state and local reports and carry artefacts from changes in reporting frequency and
  testing. It covers several waves.
