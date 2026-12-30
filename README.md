# Relational time use and daily well-being in South Korea (2019, 2024)

Analysis code. Microdata are not included; they are available from Statistics Korea's
Microdata Integrated Service (MDIS, https://mdis.mods.go.kr).

    pip install -r requirements.txt
    KTUS_PARQUET=/path/to/who_with_main_activity.parquet python analysis.py
    python figures.py

`estimators.py` holds the cross-fitted AIPW and sensitivity functions.
