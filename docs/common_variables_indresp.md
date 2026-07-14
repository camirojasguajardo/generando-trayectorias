# Variables de `indresp` presentes en las 15 olas de UKHLS

444 variables mantienen el mismo nombre en las 15 olas (el resto son modulos rotativos que no aparecen en todas). Tasa de respuesta = % de valores validos (no missing/refusal/dont-know) por ola, resumida en media/min/max a traves de las 15 olas. Solo se listan variables numericas (las de texto libre quedan afuera). La columna **Autocompletado** marca las variables que vienen del cuestionario de autocompletado (seccion privada sobre sentimientos, satisfaccion y salud mental que no todos completan: entrevistas por proxy nunca la tienen, y algunos respondentes la rechazan) en vez de la entrevista principal - su tasa de respuesta mas baja no es azar, es estructural. Ordenado de mayor a menor tasa media de respuesta.

| Variable | Descripcion | Autocompletado | Resp. media % | Resp. min % | Resp. max % |
|---|---|---|---|---|---|
| `pidp` | Cross-wave person identifier (public release) |  | 100.0 | 100.0 | 100.0 |
| `cohab_dv` | Lives with cohabitee in hh |  | 100.0 | 100.0 | 100.0 |
| `pn2pno` | Natural parent 2: PNO |  | 100.0 | 100.0 | 100.0 |
| `respf16_dv` | whether natural/adoptive/step/foster father of child under 16 |  | 100.0 | 100.0 | 100.0 |
| `respm16_dv` | whether natural/adoptive/step mother of child under 16 |  | 100.0 | 100.0 | 100.0 |
| `nchild_dv` | Number of own children in household |  | 100.0 | 100.0 | 100.0 |
| `depchl_dv` | Whether dependent child - official definition |  | 100.0 | 100.0 | 100.0 |
| `buno_dv` | benefit unit number |  | 100.0 | 100.0 | 100.0 |
| `hhtype_dv` | Composition of household, LFS-version |  | 100.0 | 100.0 | 100.0 |
| `single_dv` | Single in hh |  | 100.0 | 100.0 | 100.0 |
| `livesp_dv` | Lives with spouse in hh |  | 100.0 | 100.0 | 100.0 |
| `npns_dv` | Number of R's nat/step/adopt parents in hh |  | 100.0 | 100.0 | 100.0 |
| `hhresp_dv` | Household response status |  | 100.0 | 100.0 | 100.0 |
| `hidp` | Household identifier (public release) |  | 100.0 | 100.0 | 100.0 |
| `pns1pno` | Nat/step/adopt parent 1: PNO |  | 100.0 | 100.0 | 100.0 |
| `pns2pno` | Nat/step/adopt parent 2: PNO |  | 100.0 | 100.0 | 100.0 |
| `hhsize` | Household size, incl. absent members |  | 100.0 | 100.0 | 100.0 |
| `npn_dv` | Number of R's natural parents in hh |  | 100.0 | 100.0 | 100.0 |
| `nnssib_dv` | Number of R's nat/step/adopt siblings in hh |  | 100.0 | 100.0 | 100.0 |
| `nnsib_dv` | Number of R's natural siblings in hh |  | 100.0 | 100.0 | 100.0 |
| `pn1pno` | Natural parent 1: PNO |  | 100.0 | 100.0 | 100.0 |
| `respm16` | Mother of a child under 16 |  | 100.0 | 100.0 | 100.0 |
| `ppno` | partner's person number: PNO |  | 100.0 | 100.0 | 100.0 |
| `sppno` | Spouse's person number: PNO |  | 100.0 | 100.0 | 100.0 |
| `pno` | Person number |  | 100.0 | 100.0 | 100.0 |
| `hhorig` | Sample origin, household |  | 100.0 | 100.0 | 100.0 |
| `memorig` | Sample origin, individual |  | 100.0 | 100.0 | 100.0 |
| `psu` | Primary sampling unit |  | 100.0 | 100.0 | 100.0 |
| `strata` | Sampling strata |  | 100.0 | 100.0 | 100.0 |
| `sampst` | Sample status |  | 100.0 | 100.0 | 100.0 |
| `hgbiof` | PNO of biological father |  | 100.0 | 100.0 | 100.0 |
| `ivfio` | Individual level outcome |  | 100.0 | 100.0 | 100.0 |
| `ioutcome` | Individual outcome |  | 100.0 | 100.0 | 100.0 |
| `respf16` | Father of a child under 16 |  | 100.0 | 100.0 | 100.0 |
| `qfhighfl_dv` | Eligibility flag for QFHIGH in UKHLS format |  | 100.0 | 100.0 | 100.0 |
| `grmpno` | Grandmother: PNO |  | 100.0 | 100.0 | 100.0 |
| `grfpno` | Grandfather: PNO |  | 100.0 | 100.0 | 100.0 |
| `mnspno` | Nat/step/adopt mother: PNO |  | 100.0 | 100.0 | 100.0 |
| `mnpno` | Natural mother: PNO |  | 100.0 | 100.0 | 100.0 |
| `fnspno` | Nat/step/adopt father: PNO |  | 100.0 | 100.0 | 100.0 |
| `fnpno` | Natural father: PNO |  | 100.0 | 100.0 | 100.0 |
| `ngrp_dv` | Number of R's grandparents in hh |  | 100.0 | 100.0 | 100.0 |
| `hgbiom` | PNO of biological mother |  | 100.0 | 100.0 | 100.0 |
| `intdatm_dv` | Interview date: Month, derived |  | 100.0 | 100.0 | 100.0 |
| `intdatd_dv` | Interview date: Day, derived |  | 100.0 | 100.0 | 100.0 |
| `intdatd_if` | Interview date: Day, imputation flag |  | 100.0 | 100.0 | 100.0 |
| `intdatm_if` | Interview date: Month, imputation flag |  | 100.0 | 100.0 | 100.0 |
| `intdaty_if` | Interview date: Year, imputation flag |  | 100.0 | 100.0 | 100.0 |
| `doby_if` | DOB Year imputation flag |  | 100.0 | 100.0 | 100.0 |
| `age_if` | Imputation flag for age_dv |  | 100.0 | 100.0 | 100.0 |
| `intdaty_dv` | Interview date: Year, derived |  | 100.0 | 100.0 | 100.0 |
| `hrpno` | Household reference person: PNO |  | 100.0 | 100.0 | 100.0 |
| `hrpid` | Household reference person: PIDP |  | 100.0 | 100.0 | 100.0 |
| `sex_dv` | Sex, derived |  | 100.0 | 100.0 | 100.0 |
| `sex` | Sex |  | 100.0 | 100.0 | 100.0 |
| `rach16_dv` | Whether responsible for child under 16 |  | 100.0 | 100.0 | 100.0 |
| `fimnmisc_dv` | amount income component 2: miscellaneous income |  | 100.0 | 100.0 | 100.0 |
| `fimninvnet_dv` | amount income component 5: investment income |  | 100.0 | 100.0 | 100.0 |
| `fimnpen_dv` | amount income component 6: pension income |  | 100.0 | 100.0 | 100.0 |
| `fimnprben_dv` | amount income component 3: private benefit income |  | 100.0 | 100.0 | 100.0 |
| `fimngrs_tc` | fimngrs_dv includes top coded component (EUL version only) (EUL version only) |  | 100.0 | 100.0 | 100.0 |
| `fimnlabgrs_tc` | fimnlabgrs_dv includes top coded component (EUL version only) (EUL version only) |  | 100.0 | 100.0 | 100.0 |
| `fimnlabnet_tc` | fimnlabnet_dv includes top coded component (EUL version only) (EUL version only) |  | 100.0 | 100.0 | 100.0 |
| `fiyrinvinc_tc` | fiyrinvinc_dv includes top coded component (EUL version only) (EUL version only) |  | 100.0 | 100.0 | 100.0 |
| `fiyrinvinc_dv` | income from savings and investments, annual |  | 100.0 | 100.0 | 100.0 |
| `fibenothr_tc` | fibenothr_dv includes top coded component (EUL version only) (EUL version only) |  | 100.0 | 100.0 | 100.0 |
| `fimnsben_dv` | amount income component 7: social benefit income |  | 100.0 | 100.0 | 100.0 |
| `fimnlabgrs_if` | imputation flag fimnlabgrs_dv |  | 100.0 | 100.0 | 100.0 |
| `fimngrs_if` | imputation flag fimngrs_dv |  | 100.0 | 100.0 | 100.0 |
| `age_dv` | Age, derived from dob_dv and intdat_dv |  | 100.0 | 99.9 | 100.0 |
| `agegr13_dv` | Age group (age_dv): 13 categories |  | 100.0 | 99.9 | 100.0 |
| `agegr10_dv` | Age group (age_dv): 10 year intervals |  | 100.0 | 99.9 | 100.0 |
| `agegr5_dv` | Age group (age_dv): 5 year intervals |  | 100.0 | 99.9 | 100.0 |
| `doby_dv` | DOB: Year, derived |  | 100.0 | 99.9 | 100.0 |
| `pensioner_dv` | Whether R is of pensionable age |  | 100.0 | 99.9 | 100.0 |
| `dvage` | Age from date of birth or ageif |  | 100.0 | 99.9 | 100.0 |
| `country` | Country of residence |  | 100.0 | 99.9 | 100.0 |
| `gor_dv` | Government Office Region |  | 100.0 | 99.9 | 100.0 |
| `fimnnet_dv` | total net personal income - no deductions |  | 99.9 | 99.9 | 100.0 |
| `fimngrs_dv` | total monthly personal income gross |  | 99.9 | 99.9 | 100.0 |
| `mobuse` | Has mobile phone |  | 99.9 | 99.7 | 100.0 |
| `npensioner_dv` | Total # of pensionable age in hh |  | 99.9 | 99.6 | 100.0 |
| `fimnlabnet_dv` | amount income component 1: net labour income |  | 99.9 | 99.8 | 99.9 |
| `fimnlabgrs_dv` | total monthly labour income gross |  | 99.9 | 99.8 | 99.9 |
| `istrtdaty` | Individual interview start date (year) |  | 99.9 | 98.0 | 100.0 |
| `istrtdatd` | Individual interview start date (day) |  | 99.9 | 98.0 | 100.0 |
| `istrtdatm` | Interview start date (month) |  | 99.9 | 98.0 | 100.0 |
| `jbstat` | Current economic activity |  | 99.9 | 99.6 | 100.0 |
| `birthy` | DOB year |  | 99.9 | 99.3 | 100.0 |
| `urban_dv` | Urban or rural area, derived |  | 99.8 | 97.9 | 100.0 |
| `mastat_dv` | De facto marital status |  | 99.7 | 99.5 | 100.0 |
| `health` | Long-standing illness or disability |  | 99.7 | 99.4 | 99.9 |
| `marstat_dv` | Harmonised de facto marital status |  | 99.7 | 99.4 | 100.0 |
| `jbhas` | Did paid work last week |  | 99.6 | 99.1 | 100.0 |
| `ethn_dv` | Ethnic group (derived from multiple sources) |  | 99.6 | 99.3 | 99.9 |
| `scflag_dv` | flag for self-completion record |  | 99.6 | 93.6 | 100.0 |
| `month` | sample month |  | 99.3 | 89.8 | 100.0 |
| `hiqual_dv` | Highest qualification ever reported |  | 98.3 | 95.9 | 99.8 |
| `racel_dv` | Ethnic group incorp. all waves, codings, modes and bhps |  | 98.2 | 96.3 | 99.8 |
| `jbiindb_dv` | Current job: Industrial classification (CNEF), two digits |  | 97.3 | 92.7 | 99.7 |
| `istrtdatmm` | Individual interview start time (minutes) |  | 96.6 | 49.4 | 100.0 |
| `istrtdatss` | Individual interview start time (seconds) |  | 96.6 | 49.4 | 100.0 |
| `istrtdathh` | Individual interview start time (hours) |  | 96.6 | 49.4 | 100.0 |
| `employ` | In paid employment |  | 95.8 | 91.1 | 100.0 |
| `marstat` | Legal marital status |  | 95.7 | 91.2 | 100.0 |
| `nadoptch` | Number of respondent's adoptive/step-children in the household |  | 95.7 | 91.4 | 99.8 |
| `nch14resp` | Number of children aged under 15 that respondent is responsible for |  | 95.7 | 91.4 | 99.8 |
| `xtra5min_dv` | Received extra 5 mins EMB questions? cross-sectional |  | 95.7 | 91.4 | 99.8 |
| `nch10to15` | Number of children aged 10 to 15 that resp is parent of |  | 95.7 | 91.4 | 99.8 |
| `nch5to15` | Number of children aged 5 to 15 that resp is parent of |  | 95.7 | 91.4 | 99.8 |
| `nchunder16` | Number of children aged under 16 that resp is parent of |  | 95.7 | 91.4 | 99.8 |
| `nchresp` | Number of children aged under 16 that resp is responsible for |  | 95.7 | 91.4 | 99.8 |
| `nch415resp` | Number of children aged 4 to 15 that respondent is responsible for |  | 95.7 | 91.4 | 99.8 |
| `nnatch` | Number of respondent's biological children in the household |  | 95.7 | 91.4 | 99.8 |
| `fibenothr_if` | share of c_fibenothr_dv imputed |  | 95.7 | 91.4 | 99.8 |
| `seearngrs_if` | imputation flag var - seearngrs_dv |  | 95.7 | 91.4 | 99.8 |
| `j2pay_if` | imputation flag jb2pay_dv |  | 95.7 | 91.4 | 99.8 |
| `j2paynet_dv` | amount income component 1c: net earnings second job |  | 95.7 | 91.4 | 99.8 |
| `j2pay_dv` | pay in second job |  | 95.7 | 91.4 | 99.8 |
| `fibenothr_dv` | Total income from benefits and other sources |  | 95.7 | 91.4 | 99.8 |
| `paygu_if` | imputation flag var - paygu_dv |  | 95.7 | 91.4 | 99.8 |
| `paynu_if` | imputation flag var - paynu_dv |  | 95.7 | 91.4 | 99.8 |
| `fiyrinvinc_if` | imputation flag var fiyrinvinc_dv |  | 95.7 | 91.4 | 99.8 |
| `finnow` | Subjective financial situation - current |  | 95.2 | 91.2 | 99.0 |
| `lkmove` | Prefers to move house |  | 95.0 | 91.0 | 99.3 |
| `bensta96` | Income: Other sources: None of these |  | 94.9 | 91.1 | 98.6 |
| `bensta4` | Income: Other sources: Maintenance or Alimony |  | 94.9 | 91.1 | 98.6 |
| `bensta6` | Income: Other sources: Rent from Boarders or Lodgers (not family members) living |  | 94.9 | 91.1 | 98.6 |
| `bensta7` | Income: Other sources: Rent from any other property even if that only covers tha |  | 94.9 | 91.1 | 98.6 |
| `bensta5` | Income: Other sources: Payments from a family member not living with you |  | 94.9 | 91.1 | 98.6 |
| `bensta3` | Income: Other sources: Trade Union or Friendly Society Payment |  | 94.9 | 91.1 | 98.6 |
| `bensta2` | Income: Other sources: Other Education Grant |  | 94.9 | 91.1 | 98.6 |
| `aidxhh` | Non-residents cared for |  | 94.8 | 82.8 | 99.3 |
| `xpmove` | Expects to move in next year |  | 94.0 | 88.2 | 98.7 |
| `finfut` | Subjective financial situation - future |  | 93.7 | 89.4 | 98.2 |
| `hgpart` | PNO of husband/wife/CP |  | 93.5 | 51.6 | 100.0 |
| `scghqb` | GHQ: loss of sleep | si | 90.0 | 79.1 | 98.1 |
| `scghqg` | GHQ: enjoy day-to-day activities | si | 89.9 | 78.9 | 98.0 |
| `scghqi` | GHQ: unhappy or depressed | si | 89.9 | 79.0 | 98.0 |
| `scghqa` | GHQ: concentration | si | 89.9 | 79.1 | 98.0 |
| `scghqj` | GHQ: losing confidence | si | 89.9 | 78.9 | 98.0 |
| `scghqe` | GHQ: constantly under strain | si | 89.9 | 78.9 | 98.0 |
| `scghqd` | GHQ: capable of making decisions | si | 89.9 | 78.9 | 97.9 |
| `scghql` | GHQ: general happiness | si | 89.9 | 79.0 | 97.9 |
| `scghqh` | GHQ: ability to face problems | si | 89.9 | 78.9 | 97.9 |
| `scghqk` | GHQ: believe worthless | si | 89.9 | 78.9 | 97.9 |
| `scghqf` | GHQ: problem overcoming difficulties | si | 89.9 | 78.8 | 97.9 |
| `scghqc` | GHQ: playing a useful role | si | 89.8 | 79.0 | 97.8 |
| `scghq1_dv` | Subjective wellbeing (GHQ): Likert | si | 89.3 | 77.9 | 97.1 |
| `scghq2_dv` | Subjective wellbeing (GHQ): Caseness | si | 89.3 | 77.9 | 97.1 |
| `sclfsat1` | Satisfaction with health | si | 89.2 | 77.7 | 98.0 |
| `sclfsato` | Satisfaction with life overall | si | 89.1 | 77.6 | 97.9 |
| `sclfsat7` | Satisfaction with amount of leisure time | si | 89.1 | 77.4 | 97.9 |
| `sclfsat2` | Satisfaction with income | si | 89.1 | 77.3 | 97.8 |
| `sf12mcs_dv` | SF-12 Mental Component Summary (MCS) |  | 89.0 | 73.1 | 96.8 |
| `sf12pcs_dv` | SF-12 Physical Component Summary (PCS) |  | 89.0 | 73.1 | 96.8 |
| `ienddathh` | Time at end of individual interview (hours) |  | 87.0 | 6.7 | 99.6 |
| `ienddatss` | Time at end of individual interview (seconds) |  | 87.0 | 6.7 | 99.6 |
| `ienddatmm` | Time at end of individual interview (minutes) |  | 87.0 | 6.7 | 99.6 |
| `hgadoptf` | PNO of adoptive father |  | 86.7 | 0.1 | 100.0 |
| `hgadoptm` | PNO of adoptive mother |  | 86.7 | 0.1 | 100.0 |
| `qfhigh_dv` | Highest educational qualification |  | 86.6 | 81.5 | 99.8 |
| `ndepchl_dv` | Number of own dependent children in household |  | 84.9 | 82.2 | 86.1 |
| `aidhh` | Cares for someone in household |  | 84.2 | 77.3 | 86.0 |
| `fiyrdia` | Amount received in interest/dividends |  | 83.1 | 75.7 | 89.4 |
| `caruse` | Has use of car or van |  | 80.0 | 4.3 | 99.6 |
| `bendis3` | Income: Disability benefits: Severe Disablement Allowance |  | 75.1 | 31.8 | 98.5 |
| `bendis4` | Income: Disability benefits: Carer's Allowance |  | 75.1 | 31.8 | 98.5 |
| `bendis5` | Income: Disability benefits: Disability Living Allowance |  | 75.1 | 31.8 | 98.5 |
| `bendis2` | Income: Disability benefits: Employment and Support Allowance |  | 75.1 | 31.8 | 98.5 |
| `bendis7` | Income: Disability benefits: Attendance Allowance |  | 75.1 | 31.8 | 98.5 |
| `bendis10` | Income: Disability benefits: Sickness and Accident Insurance |  | 75.1 | 31.8 | 98.5 |
| `bendis8` | Income: Disability benefits: Industrial Injury Disablement Benefit |  | 75.1 | 31.8 | 98.5 |
| `bendis1` | Income: Disability benefits: Incapacity Benefit |  | 75.1 | 31.8 | 98.5 |
| `bendis96` | Income: Disability benefits: None of these |  | 75.1 | 31.8 | 98.5 |
| `benpen1` | Income: Pensions: State Retirement (Old Age) Pension |  | 72.9 | 23.6 | 98.7 |
| `benpen7` | Income: Pensions: Widowed Mother's Allowance, Parent's Allowance or Bereavement |  | 72.9 | 23.6 | 98.7 |
| `benpen6` | Income: Pensions: Widow's or War Widow's Pension |  | 72.9 | 23.6 | 98.7 |
| `benpen5` | Income: Pensions: Private Pension or Annuity |  | 72.9 | 23.6 | 98.7 |
| `benpen8` | Income: Pensions: War Disablement Pension |  | 72.9 | 23.6 | 98.7 |
| `benpen96` | Income: Pensions: None of these |  | 72.9 | 23.6 | 98.7 |
| `benpen4` | Income: Pensions: Pension Credit including Guarantee Credit & Savings Credit |  | 72.9 | 23.6 | 98.7 |
| `benpen3` | Income: Pensions: A pension from a spouse's previous employer |  | 72.9 | 23.6 | 98.7 |
| `benpen2` | Income: Pensions: A pension from a previous employer |  | 72.9 | 23.6 | 98.7 |
| `disdif11` | Type of impairment or disability: Difficulties with own personal care |  | 67.9 | 31.2 | 99.7 |
| `disdif1` | Type of impairment or disability: Mobility (moving around at home and walking) |  | 67.9 | 31.2 | 99.7 |
| `disdif3` | Type of impairment or disability: Manual dexterity (using your hands to carry ou |  | 67.9 | 31.2 | 99.7 |
| `disdif12` | Type of impairment or disability: Other health problem or disability |  | 67.9 | 31.2 | 99.7 |
| `disdif9` | Type of impairment or disability: Recognising when you are in physical danger |  | 67.9 | 31.2 | 99.7 |
| `disdif8` | Type of impairment or disability: Memory or ability to concentrate, learn or und |  | 67.9 | 31.2 | 99.7 |
| `disdif7` | Type of impairment or disability: Communication or speech problems |  | 67.9 | 31.2 | 99.7 |
| `disdif6` | Type of impairment or disability: Sight (apart from wearing standard glasses) |  | 67.9 | 31.2 | 99.7 |
| `disdif5` | Type of impairment or disability: Hearing (apart from using a standard hearing a |  | 67.9 | 31.2 | 99.7 |
| `disdif4` | Type of impairment or disability: Continence (bladder and bowel control) |  | 67.9 | 31.2 | 99.7 |
| `disdif2` | Type of impairment or disability: Lifting, carrying or moving objects |  | 67.9 | 31.2 | 99.7 |
| `disdif96` | Type of impairment or disability: None of these |  | 67.9 | 31.2 | 99.7 |
| `disdif10` | Type of impairment or disability: Your physical co-ordination (e.g. balance) |  | 67.9 | 31.2 | 99.7 |
| `ppid` | partner's person identifier: PIDP |  | 62.2 | 61.3 | 62.9 |
| `ppsex` | Partner's sex |  | 62.2 | 61.3 | 62.9 |
| `ivprsnt` | Anyone present during interview |  | 58.8 | 11.3 | 93.3 |
| `jbsemp` | Employed or self-employed: current job |  | 55.9 | 53.3 | 57.9 |
| `jbterm1` | Current job: permanent or temporary |  | 55.9 | 53.3 | 57.8 |
| `jbes2000` | Current job: Employment Status 2000 |  | 55.6 | 52.3 | 57.9 |
| `jbsoc00_cc` | Current job: SOC 2000 (condensed 3 digits version) |  | 54.3 | 49.7 | 57.1 |
| `jbnssec_dv` | Current job: NS-SEC |  | 54.2 | 49.7 | 57.0 |
| `jbrgsc_dv` | Current job: Registrar General's Social Class |  | 54.2 | 49.7 | 57.0 |
| `jbseg_dv` | Current job: Socio-economic Group |  | 54.2 | 49.7 | 57.0 |
| `jbnssec8_dv` | Current job: Eight Class NS-SEC |  | 54.2 | 49.7 | 57.0 |
| `jbnssec5_dv` | Current job: Five Class NS-SEC |  | 54.2 | 49.7 | 57.0 |
| `jbnssec3_dv` | Current job: Three Class NS-SEC |  | 54.2 | 49.7 | 57.0 |
| `jbisco88_cc` | Current job: ISCO88 (condensed 3 digits version) |  | 53.5 | 49.1 | 56.4 |
| `jbsic07_cc` | Current job: SIC 2007 (condensed 2-digit version) |  | 53.3 | 46.7 | 57.2 |
| `jbsat` | Job satisfaction |  | 53.0 | 47.5 | 55.2 |
| `jbft_dv` | Full or part-time employee |  | 52.3 | 50.6 | 54.4 |
| `sppid` | Spouse's person identifier: PIDP |  | 51.0 | 50.2 | 52.6 |
| `livesp` | Live with spouse |  | 50.2 | 47.2 | 53.0 |
| `julk4wk` | Looked for work in last 4 weeks |  | 48.7 | 39.0 | 99.2 |
| `jbpl` | Work location |  | 48.3 | 46.8 | 49.4 |
| `jbmngr` | Managerial duties: current job |  | 48.2 | 46.8 | 49.3 |
| `jbhrs` | No. of hours normally worked per week |  | 47.6 | 45.5 | 49.0 |
| `jbsize` | No. employed at workplace: current job |  | 46.9 | 44.2 | 49.1 |
| `jboff` | No work last week but has paid job |  | 46.8 | 44.9 | 49.8 |
| `paynu_dv` | usual net pay per month: current job |  | 46.6 | 44.7 | 48.2 |
| `paygu_dv` | usual gross pay per month: current job |  | 46.6 | 44.7 | 48.2 |
| `paytyp` | Salaried or paid by the hour |  | 45.9 | 43.4 | 47.2 |
| `jbsect` | Private company |  | 45.8 | 43.7 | 47.1 |
| `jbot` | No. of overtime hours in normal week |  | 45.5 | 43.0 | 46.7 |
| `jbttwt` | Minutes spent travelling to work |  | 41.4 | 33.5 | 44.9 |
| `payg_dv` | gross pay per month in current job: last payment |  | 41.1 | 39.3 | 42.4 |
| `payn_dv` | net pay per month in current job: last payment |  | 41.1 | 39.3 | 42.4 |
| `payusl` | Last take home pay the usual amount |  | 41.1 | 39.2 | 42.2 |
| `paynl` | take home pay at last payment |  | 40.4 | 38.6 | 41.5 |
| `paygwc` | Pay period: gross pay |  | 40.1 | 38.0 | 43.0 |
| `paygl` | gross pay at last payment |  | 39.4 | 38.0 | 40.2 |
| `julkjb` | Would like a regular paid job |  | 37.9 | 35.4 | 41.5 |
| `paynwc` | Pay period: take home pay |  | 37.7 | 35.3 | 41.0 |
| `drive` | Has driving licence |  | 35.3 | 19.7 | 99.7 |
| `sf1` | General health |  | 35.1 | 0.2 | 100.0 |
| `jliindb_dv` | Last job: Industrial classification (CNEF), two digits |  | 35.0 | 3.8 | 49.9 |
| `livewith` | Live with someone as a couple |  | 31.2 | 30.5 | 34.8 |
| `ovtpay` | Additional pay for extra hours |  | 30.1 | 27.7 | 32.6 |
| `oprlg` | Whether belong to a religion |  | 27.3 | 0.8 | 99.0 |
| `lingua` | Language translation needed in |  | 24.8 | 2.1 | 92.3 |
| `jbotpd` | No. of hours worked as paid overtime |  | 18.8 | 17.6 | 19.9 |
| `natid97` | National identity: Other |  | 18.5 | 2.8 | 99.1 |
| `natid1` | National identity: English |  | 18.5 | 2.8 | 99.1 |
| `natid2` | National identity: Welsh |  | 18.5 | 2.8 | 99.1 |
| `natid3` | National identity: Scottish |  | 18.5 | 2.8 | 99.1 |
| `natid4` | National identity: Northern Irish |  | 18.5 | 2.8 | 99.1 |
| `natid5` | National identity: British |  | 18.5 | 2.8 | 99.1 |
| `natid6` | National identity: Irish |  | 18.5 | 2.8 | 99.1 |
| `racel` | Ethnic group |  | 17.2 | 2.5 | 93.5 |
| `netuse` | Regularly uses internet |  | 16.7 | 0.2 | 100.0 |
| `jbsectpub` | Non-private organisation |  | 16.7 | 15.2 | 18.4 |
| `jbbgy` | Year started current job |  | 16.7 | 1.5 | 55.3 |
| `benctc` | Income: Receives Child Tax Credit |  | 16.3 | 9.4 | 22.2 |
| `aidhrs` | Hours per week spent caring |  | 16.2 | 15.3 | 17.7 |
| `jbbgm` | Month started current job |  | 15.8 | 1.4 | 53.5 |
| `pns1pid` | Nat/step/adopt parent 1: PIDP |  | 14.8 | 12.6 | 15.8 |
| `pns1sex` | Nat/step/adopt parent 1: Sex |  | 14.8 | 12.6 | 15.8 |
| `pn1pid` | Natural parent 1: PIDP |  | 14.7 | 12.5 | 15.6 |
| `pn1sex` | Natural parent 1: Sex |  | 14.7 | 12.5 | 15.6 |
| `jbbgd` | Day started current job |  | 14.4 | 1.1 | 50.7 |
| `ccare` | Uses childcare |  | 14.1 | 11.7 | 17.1 |
| `mnspid` | Nat/step/adopt mother: PIDP |  | 14.1 | 12.0 | 15.0 |
| `ukborn` | Born in UK |  | 14.0 | 2.7 | 100.0 |
| `mnpid` | Natural mother: PIDP |  | 13.8 | 11.7 | 14.7 |
| `school` | Never went to/still at school |  | 13.8 | 2.7 | 99.7 |
| `oprlg1` | Religion: E/S/W |  | 13.5 | 0.5 | 49.6 |
| `mvever` | Lived at address whole life |  | 13.5 | 2.7 | 100.0 |
| `qfhigh` | Highest qualification |  | 13.3 | 2.4 | 99.8 |
| `qfvoc1` | Vocational qualifications: Youth training certificate |  | 13.0 | 2.4 | 99.7 |
| `qfvoc2` | Vocational qualifications: Key Skills |  | 13.0 | 2.4 | 99.7 |
| `qfvoc96` | Vocational qualifications: None of the above |  | 13.0 | 2.4 | 99.7 |
| `qfvoc14` | Vocational qualifications: SCOTVEC/SCOTEC/SCOTBEC |  | 13.0 | 2.4 | 99.7 |
| `qfvoc13` | Vocational qualifications: BTEC/BEC/TEC/EdExcel/LQL |  | 13.0 | 2.4 | 99.7 |
| `qfvoc12` | Vocational qualifications: ONC/OND |  | 13.0 | 2.4 | 99.7 |
| `qfvoc11` | Vocational qualifications: HNC/HND |  | 13.0 | 2.4 | 99.7 |
| `qfvoc8` | Vocational qualifications: GNVQ/GSVQ |  | 13.0 | 2.4 | 99.7 |
| `qfvoc7` | Vocational qualifications: City and Guilds Cert |  | 13.0 | 2.4 | 99.7 |
| `qfvoc6` | Vocational qualifications: RSA/OCR/Cleri/comm qual |  | 13.0 | 2.4 | 99.7 |
| `qfvoc5` | Vocational qualifications: Modern/trade apprentice |  | 13.0 | 2.4 | 99.7 |
| `qfvoc4` | Vocational qualifications: Entry lvl qual (Wales) |  | 13.0 | 2.4 | 99.7 |
| `qfvoc3` | Vocational qualifications: Basic skills |  | 13.0 | 2.4 | 99.7 |
| `qfvoc15` | Vocational qualifications: Other voc/tech/prof qual |  | 13.0 | 2.4 | 99.7 |
| `basrate` | Basic pay hourly rate |  | 12.6 | 11.0 | 13.6 |
| `scend` | School leaving age |  | 12.4 | 1.9 | 96.8 |
| `fenow` | Still in further education |  | 12.4 | 1.8 | 96.8 |
| `mlstat` | Present legal marital status |  | 12.0 | 2.6 | 93.6 |
| `mlstatchk` | Present legal marital status check |  | 12.0 | 2.6 | 93.6 |
| `mvyr` | Year moved to current address |  | 11.7 | 1.7 | 94.4 |
| `mvmnth` | Month moved to current address |  | 11.6 | 1.8 | 92.0 |
| `macob` | Country mother born in |  | 10.8 | 1.6 | 93.3 |
| `pacob` | Country father born in |  | 10.8 | 1.6 | 92.9 |
| `maju` | Mother not working when resp. aged 14 |  | 10.8 | 1.6 | 93.2 |
| `paju` | Father not working when resp. aged 14 |  | 10.7 | 1.6 | 93.1 |
| `aidhu1` | Caring: relation to 1st non-res dependent |  | 10.5 | 9.7 | 11.9 |
| `naidxhh` | Number of non-residents cared for |  | 10.5 | 9.7 | 11.9 |
| `qfvoc10` | Vocational qualifications: NVQ/SVQ - Level 3 - 5 |  | 10.4 | 0.0 | 99.7 |
| `qfvoc9` | Vocational qualifications: NVQ/SVQ - Level 1 - 2 |  | 10.4 | 0.0 | 99.7 |
| `fnspid` | Nat/step/adopt father: PIDP |  | 10.4 | 8.4 | 11.0 |
| `jubgn` | Able to start work within 2 weeks |  | 10.1 | 8.8 | 12.5 |
| `pns2pid` | Nat/step/adopt parent 2: PIDP |  | 9.7 | 7.8 | 10.3 |
| `pns2sex` | Nat/step/adopt parent 2: Sex |  | 9.7 | 7.8 | 10.3 |
| `fnpid` | Natural father: PIDP |  | 9.2 | 7.4 | 9.9 |
| `pn2pid` | Natural parent 2: PIDP |  | 8.4 | 6.6 | 9.1 |
| `pn2sex` | Natural parent 2: Sex |  | 8.4 | 6.6 | 9.1 |
| `pasoc10_cc` | Father's SOC 2010, resp aged 14, condensed |  | 8.4 | 0.9 | 76.2 |
| `pasoc90_cc` | Father's SOC 1990, resp aged 14, condensed |  | 8.4 | 0.9 | 76.1 |
| `pasoc00_cc` | Father's SOC 2000, resp aged 14, condensed |  | 8.4 | 0.9 | 76.1 |
| `panssec8_dv` | Father's job: NSSEC 8 classes, resp aged 14 |  | 8.4 | 0.9 | 76.1 |
| `lprnt` | Ever had/fathered children |  | 8.0 | 0.0 | 62.6 |
| `j1soc10_cc` | First job: SOC 2010, condensed |  | 7.7 | 0.9 | 46.1 |
| `j1nssec8_dv` | own first job: NSSEC 8 classes |  | 7.7 | 0.9 | 46.1 |
| `j1soc00_cc` | First job: SOC 2000, condensed |  | 7.7 | 0.9 | 46.1 |
| `j1soc90_cc` | First job: SOC 1990, condensed |  | 7.7 | 0.9 | 46.1 |
| `jsboss` | S/emp: hires employees |  | 7.5 | 6.3 | 8.5 |
| `jspl` | S/emp: work location |  | 7.4 | 6.2 | 8.5 |
| `jstypeb` | S/emp: nature of employment |  | 7.4 | 6.2 | 8.5 |
| `jshrs` | S/emp: hours normally worked per week |  | 7.2 | 6.0 | 8.1 |
| `aidhua4` | Resp. aids person number 4 |  | 7.2 | 6.6 | 8.1 |
| `aidhua14` | Resp. aids person number 14 |  | 7.2 | 6.6 | 8.1 |
| `aidhua16` | Resp. aids person number 16 |  | 7.2 | 6.6 | 8.1 |
| `aidhua15` | Resp. aids person number 15 |  | 7.2 | 6.6 | 8.1 |
| `aidhua3` | Resp. aids person number 3 |  | 7.2 | 6.6 | 8.1 |
| `aidhua12` | Resp. aids person number 12 |  | 7.2 | 6.6 | 8.1 |
| `aidhua2` | Resp. aids person number 2 |  | 7.2 | 6.6 | 8.1 |
| `aidhua1` | Resp. aids person number 1 |  | 7.2 | 6.6 | 8.1 |
| `aidhua13` | Resp. aids person number 13 |  | 7.2 | 6.6 | 8.1 |
| `aidhua11` | Resp. aids person number 11 |  | 7.2 | 6.6 | 8.1 |
| `aidhua5` | Resp. aids person number 5 |  | 7.2 | 6.6 | 8.1 |
| `aidhua6` | Resp. aids person number 6 |  | 7.2 | 6.6 | 8.1 |
| `aidhua7` | Resp. aids person number 7 |  | 7.2 | 6.6 | 8.1 |
| `aidhua8` | Resp. aids person number 8 |  | 7.2 | 6.6 | 8.1 |
| `aidhua9` | Resp. aids person number 9 |  | 7.2 | 6.6 | 8.1 |
| `aidhua10` | Resp. aids person number 10 |  | 7.2 | 6.6 | 8.1 |
| `seearnnet_dv` | self employment earnings - net |  | 6.9 | 6.2 | 7.6 |
| `seearngrs_dv` | self employment earnings - gross |  | 6.9 | 6.2 | 7.6 |
| `lnprnt` | No. of children natural parent to |  | 6.9 | 0.0 | 67.7 |
| `jsaccs` | S/emp: draws up profit/loss accounts |  | 6.8 | 6.0 | 7.5 |
| `nmar` | Number of times resp married |  | 6.7 | 0.5 | 64.1 |
| `ovtrate` | Overtime pay hourly rate |  | 6.3 | 5.4 | 7.1 |
| `feend` | Further education leaving age |  | 6.2 | 1.0 | 44.3 |
| `fiyrdb1` | Over 500 in interest/dividends |  | 5.9 | 3.2 | 10.0 |
| `masoc10_cc` | Mother's SOC 2010, resp aged 14, condensed |  | 5.7 | 0.6 | 49.3 |
| `masoc00_cc` | Mother's SOC 2000, resp aged 14, condensed |  | 5.7 | 0.6 | 49.3 |
| `masoc90_cc` | Mother's SOC 1990, resp aged 14, condensed |  | 5.7 | 0.6 | 49.3 |
| `manssec8_dv` | Mother's job: NSSEC 8 classes, resp aged 14 |  | 5.7 | 0.6 | 49.3 |
| `edtype` | Type of educational institution attending |  | 5.7 | 4.6 | 6.7 |
| `oprlg0` | Religion brought up in: E/S/W |  | 5.5 | 0.2 | 39.9 |
| `jspart` | S/emp: own account or partnership |  | 5.5 | 4.7 | 6.2 |
| `jbterm2` | Type of non-permanent job |  | 5.4 | 4.8 | 6.0 |
| `jsprem` | S/emp: date accounts ended: month |  | 5.1 | 4.2 | 5.8 |
| `jsprbm` | S/emp: date accounts began: month |  | 5.1 | 4.2 | 5.8 |
| `jsprby4` | S/emp: date accounts began: year |  | 4.8 | 3.4 | 5.8 |
| `ccwork` | Other arrangements for child whilst working |  | 4.7 | 3.9 | 5.4 |
| `jbhad` | Ever had paid employment |  | 4.7 | 0.5 | 39.2 |
| `aideft` | Caring prevents paid employment |  | 4.7 | 4.2 | 5.6 |
| `citzn3` | citizen of other country |  | 4.7 | 0.5 | 17.7 |
| `citzn2` | citizen of country of birth |  | 4.7 | 0.5 | 17.7 |
| `citzn1` | UK citizen uk citizen |  | 4.7 | 0.5 | 17.7 |
| `jsprey4` | S/emp: date accounts ended: year |  | 4.7 | 2.7 | 5.8 |
| `prel` | Rel between proxy and proxy informant |  | 4.3 | 0.2 | 8.6 |
| `pripn` | PNO of proxy informant |  | 4.3 | 0.2 | 8.6 |
| `preason` | Reason for proxy |  | 4.3 | 0.2 | 8.6 |
| `jsttwt` | S/emp: commuting time provided |  | 4.3 | 3.5 | 4.9 |
| `pbnft1` | Income types received: NI Retirement/State Retirement (old age) Pension |  | 4.2 | 0.2 | 8.4 |
| `pbnft8` | Income types received: Housing Benefit/Rent Rebate |  | 4.2 | 0.2 | 8.4 |
| `pbnft4` | Income types received: Job Seekers Allowance (Unemployment) and/or Income Suppor |  | 4.2 | 0.2 | 8.4 |
| `pbnft9` | Income types received: Incapacity Benefit (Replaces Invalidity and NI Sickness B |  | 4.2 | 0.2 | 8.4 |
| `pbnft5` | Income types received: Employment and Support Allowance |  | 4.2 | 0.2 | 8.4 |
| `pbnft10` | Income types received: Any other state benefit |  | 4.2 | 0.2 | 8.4 |
| `pbnft11` | Income types received: Child Tax Credit |  | 4.2 | 0.2 | 8.4 |
| `pbnft12` | Income types received: Pension Credit |  | 4.2 | 0.2 | 8.4 |
| `pbnft96` | Income types received: None of these |  | 4.2 | 0.2 | 8.4 |
| `pbnft6` | Income types received: Child Benefit |  | 4.2 | 0.2 | 8.4 |
| `pbnft2` | Income types received: Pension from previous employer(s) |  | 4.2 | 0.2 | 8.4 |
| `pbnft7` | Income types received: Working Tax Credit (formerly Working Family Tax Credit an |  | 4.2 | 0.2 | 8.4 |
| `pbnft3` | Income types received: Disability Living Allowance |  | 4.2 | 0.2 | 8.4 |
| `fiyrdb6` | Over 100 in interest/dividends |  | 4.0 | 2.1 | 7.0 |
| `schlloc` | Place of school |  | 3.4 | 1.3 | 15.2 |
| `extrate` | Additional pay for extra hours hourly rate |  | 3.4 | 2.9 | 4.0 |
| `jboffy` | Reason off work last week |  | 3.3 | 2.9 | 5.3 |
| `jlsemp` | Employee or self employed, last job |  | 3.3 | 0.3 | 31.6 |
| `jles2000` | Last job: Employment Status 2000 |  | 3.3 | 0.3 | 31.6 |
| `jsprf` | s/emp: net profit in last yearly account |  | 3.3 | 2.8 | 3.6 |
| `julk4x96` | Looked for work in last 4 weeks: Or none of these steps |  | 3.2 | 2.3 | 4.9 |
| `julk4x4` | Looked for work in last 4 weeks: Contacted a private employment agency or job ce |  | 3.2 | 2.3 | 4.9 |
| `julk4x6` | Looked for work in last 4 weeks: Taken steps to start your own business |  | 3.2 | 2.3 | 4.9 |
| `julk4x5` | Looked for work in last 4 weeks: Asked friends or contacts |  | 3.2 | 2.3 | 4.9 |
| `julk4x1` | Looked for work in last 4 weeks: Applied directly to an employer |  | 3.2 | 2.3 | 4.9 |
| `julk4x3` | Looked for work in last 4 weeks: Searched for jobs/information about jobs on the |  | 3.2 | 2.3 | 4.9 |
| `julk4x2` | Looked for work in last 4 weeks: Studied or replied to advertisements |  | 3.2 | 2.3 | 4.9 |
| `payruk` | Father ever lived in UK |  | 3.2 | 0.4 | 24.2 |
| `jsprls` | Sole accounts: Whether profit/loss |  | 3.2 | 2.8 | 3.6 |
| `qualoc` | UK or non-UK qualification |  | 3.2 | 0.0 | 33.8 |
| `jlsoc00_cc` | Last job: SOC 2000, condensed |  | 3.2 | 0.2 | 31.4 |
| `jlnssec8_dv` | Last job: Eight Class NS-SEC |  | 3.2 | 0.2 | 31.4 |
| `jlnssec_dv` | Last job: NS-SEC |  | 3.2 | 0.2 | 31.4 |
| `jlrgsc_dv` | Last job: Registrar General's Social Class |  | 3.2 | 0.2 | 31.4 |
| `jlnssec5_dv` | Last job: Five Class NS-SEC |  | 3.2 | 0.2 | 31.4 |
| `jlnssec3_dv` | Last job: Three Class NS-SEC |  | 3.2 | 0.2 | 31.4 |
| `jlseg_dv` | Last job: Socio-economic Group |  | 3.2 | 0.2 | 31.4 |
| `jlendy` | Year left last job |  | 3.2 | 0.2 | 30.8 |
| `jlsic07_cc` | Last job: SIC 2007, condensed |  | 3.2 | 0.2 | 30.9 |
| `jlisco88_cc` | Last job: ISCO88 (condensed 3 digits version) |  | 3.1 | 0.2 | 30.8 |
| `mayruk` | Mother ever lived in UK |  | 3.1 | 0.4 | 23.6 |
| `jsttwtb` | S/emp: commuting time |  | 3.1 | 2.8 | 3.5 |
| `jlsize` | Number of people employed at workplace, last job employee |  | 3.0 | 0.2 | 29.4 |
| `jlmngr` | Managerial duties, last job |  | 3.0 | 0.2 | 28.8 |
| `jsprtx` | Sole accounts: whether before tax |  | 3.0 | 2.5 | 3.4 |
| `prfitb` | Total personal income |  | 3.0 | 0.1 | 6.7 |
| `jsprni` | Sole accounts: whether before NI |  | 3.0 | 2.5 | 3.3 |
| `jlendm` | Month left last job |  | 2.9 | 0.2 | 29.1 |
| `payu` | Usual pay |  | 2.9 | 2.3 | 3.6 |
| `payuwc` | Pay period: usual pay |  | 2.9 | 2.3 | 3.6 |
| `payug` | Usual pay: gross/net of deductions |  | 2.9 | 2.3 | 3.6 |
| `payu_dv` | usual pay per month if different from last |  | 2.9 | 2.3 | 3.6 |
| `plbornc` | Country of birth |  | 2.8 | 0.3 | 19.1 |
| `yr2uk4` | Year came to Britain |  | 2.8 | 0.2 | 18.9 |
| `jspayu` | Average income from job/business |  | 2.7 | 1.0 | 3.9 |
| `jspayw` | Job/business income: pay period (weeks) |  | 2.6 | 1.0 | 3.9 |
| `jspytx` | Job/business income: whether before tax |  | 2.6 | 1.0 | 3.9 |
| `jspyni` | Job/business income: whether before NI |  | 2.6 | 1.0 | 3.8 |
| `aidhu2` | Caring: relation to 2nd non-res dependent |  | 2.5 | 2.1 | 3.1 |
| `edasp` | Highest level exam like to get b/f leave school/college |  | 2.5 | 1.9 | 3.3 |
| `ch1by4` | DOB of eldest child: Year |  | 2.1 | 0.0 | 6.8 |
| `prearn` | Total earnings |  | 1.8 | 0.0 | 4.2 |
| `pjulk4wk` | Looked for work in last 4 weeks |  | 1.7 | 0.1 | 3.2 |
| `niact` | Religion active: NI |  | 1.6 | 0.1 | 6.2 |
| `nirel` | Religion: NI |  | 1.3 | 0.1 | 5.2 |
| `jssize` | S/emp: number of employees |  | 1.2 | 0.9 | 1.6 |
| `fiyrdb2` | Over 1000 in interest/dividends |  | 1.2 | 0.5 | 2.0 |
| `racelo_code` | Specific code for generic ethnic groups |  | 1.1 | 0.1 | 5.8 |
| `fiyrdb3` | Over 5000 in interest/dividends |  | 0.5 | 0.2 | 0.9 |
| `grmpid` | Grandmother: PIDP |  | 0.4 | 0.3 | 0.5 |
| `fiyrdb4` | Over 2500 in interest/dividends |  | 0.3 | 0.1 | 0.6 |
| `jlboss` | Hired employees, last job |  | 0.3 | 0.0 | 2.8 |
| `oprlg0ni` | Religion brought up in: NI |  | 0.2 | 0.0 | 0.8 |
| `grfpid` | Grandfather: PIDP |  | 0.2 | 0.1 | 0.3 |
| `fiyrdb5` | Over 10000 in interest/dividends |  | 0.1 | 0.1 | 0.2 |
| `pjbptft` | Part-time or full-time: current job |  | 0.1 | 0.0 | 0.2 |
| `pjsptft` | S/emp: part-time or full-time |  | 0.0 | 0.0 | 0.1 |
| `adresp15_dv` | PNO of person responsible for child under 16 |  | 0.0 | 0.0 | 0.0 |
