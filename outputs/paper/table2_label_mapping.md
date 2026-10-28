# Table 2. Label-family mapping (rows after cleaning)

| Family | CIC-IDS2017 | CSE-CIC-IDS2018 | NF-ToN-IoT-v3 | NF-CSE-CIC-IDS2018-v3 |
|---|---|---|---|---|
| Benign | Benign (1,859,679) | Benign (4,743,647) | Benign (938,842) | Benign (8,018,534) |
| DoS | DoS GoldenEye (10,277); DoS Hulk (172,530); DoS Slowhttptest (5,228); DoS slowloris (5,372) | DoS attacks-GoldenEye (41,392); DoS attacks-Hulk (145,199); DoS attacks-Slowloris (9,660) | dos (34,023) | DoS_attacks-GoldenEye (27,410); DoS_attacks-Hulk (100,071); DoS_attacks-Slowloris (3,510) |
| DDoS | DDoS (127,992) | DDOS attack-HOIC (198,860); DDOS attack-LOIC-UDP (1,730); DDoS attacks-LOIC-HTTP (575,012) | ddos (448,407) | DDOS_attack-HOIC (244,060); DDOS_attack-LOIC-UDP (1,723); DDoS_attacks-LOIC-HTTP (265,826) |
| BruteForce | FTP-Patator (5,927); SSH-Patator (3,217) | SSH-Bruteforce (94,048) | password (689,559) | SSH-Bruteforce (93,980) |
| Web | Web Attack - Brute Force (1,470); Web Attack - Sql Injection (21); Web Attack - XSS (652) | Brute Force -Web (545); Brute Force -XSS (218); SQL Injection (77) | injection (333,860); xss (1,537,877) | Brute_Force_-Web (588); SQL_Injection (91) |
| Botnet | Bot (1,397) | Bot (144,058) | – | – |
| Other (excluded from the family task) | – | – | Backdoor (19,955); mitm (4,664); ransomware (2,683); scanning (35,897) | Bot (2,804); Infilteration (26,483) |
| Dropped | Heartbleed; Infiltration; PortScan | Infilteration; FTP-BruteForce (known invalid); DoS attacks-SlowHTTPTest (known invalid) | – | FTP-BruteForce (known invalid); DoS_attacks-SlowHTTPTest (known invalid); Brute_Force_-XSS (known invalid) |

- Scenario A task: 6 families (Benign, DoS, DDoS, BruteForce, Web, Botnet). Scenario B binary task: label 0/1 on all three NetFlow datasets (NF-UNSW-NB15-v3 is binary only). Scenario B family task: NF-ToN-IoT-v3 ↔ NF-CSE-CIC-IDS2018-v3 over 5 families; rows of family Other are excluded from that task only.
- BruteForce is SSH-only on the CIC-IDS2018 side (FTP-BruteForce is a known-invalid class).
- Known invalid: every row collapses to a single feature vector shared with other labels after cleaning.
