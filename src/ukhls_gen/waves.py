# Wave-letter <-> wave-number/year mapping for Understanding Society (UKHLS).
#
# Fieldwork periods are approximate (each wave spans ~24 months of continuous
# interviewing); check UKDA-6614-stata/mrdoc/pdf/6614_main_survey_user_guide.pdf
# inside the raw zip for exact per-wave dates.

UKHLS_WAVES = {
    1: ("a", "2009-2011"),
    2: ("b", "2010-2012"),
    3: ("c", "2011-2013"),
    4: ("d", "2012-2014"),
    5: ("e", "2013-2015"),
    6: ("f", "2014-2016"),
    7: ("g", "2015-2017"),
    8: ("h", "2016-2018"),
    9: ("i", "2017-2019"),
    10: ("j", "2018-2020"),
    11: ("k", "2019-2021"),
    12: ("l", "2020-2022"),
    13: ("m", "2021-2023"),
    14: ("n", "2022-2024"),
    15: ("o", "2023-2025"),
}

WAVE_LETTER_TO_NUMBER = {letter: num for num, (letter, _) in UKHLS_WAVES.items()}
