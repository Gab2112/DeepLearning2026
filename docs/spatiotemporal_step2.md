# Step 2 — Audit del protocollo spazio-temporale

## Riproduzione

Dalla root della repository, dopo aver integrato il Passaggio 1, con ambiente Python attivo:

```powershell
python -m unittest discover -s tests -p test_spatiotemporal_audit.py -v
python -m src.data.audit_spatiotemporal_split --manifest runs/spatiotemporal/split.json --output runs/spatiotemporal/leakage_audit.json
```

Il modulo è indipendente dal classificatore del Passaggio 1 e legge esclusivamente il train ufficiale locale (NPZ affidabili con object array) e il suo manifest. Non modifica dataset, manifest, scaler, checkpoint, configurazioni o training. In caso di violazione interrompe l'esecuzione con un errore; un report precedente eventualmente presente non è prova di un nuovo run riuscito.

## Risultati sui dati forniti

Manifest SHA-256: `e9d06842e2fe6127602b77b6deb00cb2926c7121229e2ac5188ba2eb76cfc0c8`, coincidente con il log locale dell'utente.

| Split | Finestre | Tile effettive | Prima data nello storico | Ultima data futura |
|---|---:|---:|---|---|
| fitting | 46086 | 69 | 2017-06-03 | 2018-12-31 |
| val_spatial | 12306 | 13 | 2017-05-14 | 2018-12-31 |
| val_temporal | 30517 | 60 | 2019-01-31 | 2019-12-31 |
| val_combined | 5728 | 12 | 2019-02-01 | 2019-12-31 |
| reserve | 1467 | 28 | 2020-01-01 | 2020-05-30 |
| excluded | 8595 | 40 | 2018-10-24 | 2020-02-21 |

- 104699 finestre, ciascuna assegnata una sola volta; 84 hash temporali verificati, 104699 record di metadati e posizioni target verificati.
- Ultima data dei periodi early: 2018-12-31; prima dei periodi late: 2019-01-31. I 30 giorni del gennaio 2019 tra tali date sono liberi nelle partizioni attive. Non si presume che tutte le finestre durino meno di 30 giorni: la durata massima osservata è 96 giorni di calendario inclusivi. Si controllano gli intervalli completi.
- 22197 identificativi CSV distinti in tutto il train ufficiale; nessun identificativo condiviso tra tile diverse.
- Fitting/val_spatial e fitting/val_combined: zero tile e zero CSV condivisi. Fitting/val_temporal: 60 tile e 326 CSV condivisi, zero CSV con intervalli intersecanti. Val_spatial/val_combined: 11 tile e 194 CSV condivisi, zero CSV con intervalli intersecanti. Tutte le sei coppie di partizioni attive sono state controllate.
- 11 test unitari del nuovo audit superati, inclusi casi negativi di duplicazione, assegnazione temporale errata, hash alterati, metadati incoerenti e posizioni target errate.

## Limiti

L'audit certifica la separazione delle finestre rispetto a timestamp, tile e identificativi CSV presenti nei metadati; non certifica l'assenza di correlazione spaziale, sovrapposizioni geometriche tra sorgenti con nomi diversi o eventuali duplicati di contenuto con identificativi diversi. Lo split temporale consente intenzionalmente la stessa sorgente geografica in anni distinti. Non vengono lette le partizioni ufficiali ID/OOD né i valori degli indici. Il controllo delle posizioni target non dimostra che queste siano disponibili al momento dell'inferenza. Nessuno scaler o checkpoint preesistente è certificato: occorre applicare il manifest a ogni futura fase di fitting e training, senza usare statistiche o pesi appresi sulle finestre riservate alla validation. Non è stata modificata la pipeline di addestramento.

Nessun nuovo branch o commit remoto è stato creato. Aggiungere i file alla copia locale sul branch di lavoro esistente, previo controllo di `git status` e dello staging.
