# Labels That Leave No Trace: code, protocols and results

Companion repository for *"Labels That Leave No Trace: A Label-Validity and Observability Audit of the CIC-PQC_OAV Post-Quantum TLS 1.3 Benchmark"* (Ahsan Ali, Adil Afzal et al., 2026; submitted to *Computers & Security*). In the paper the dataset is called PQC-OAV; "CIC" refers to the Canadian Institute for Cybersecurity.

The repository holds everything needed to reproduce the manuscript's numbers:

- the PQC-OAV audit code;
- the post-quantum TLS testbed (generator, extractor, hash-frozen analysis plan);
- per-session testbed data and ClientHello captures;
- all result tables and figure-source data.

`SCRIPT_MAP.md` maps every table and figure of the manuscript and supplement to the script and output file behind it.

## Data not included

These items are not included, for licensing or ownership reasons (see `DATA_NOT_INCLUDED.md`):

- **The CIC-PQC_OAV dataset.** Download it from the [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/pqc-oav-dataset-2025.html) and cite the dataset authors.
- **The Junaid et al. derivative.** It is on IEEE DataPort.
- **Anything copied from either dataset row by row.** This includes the record-supported annotation layer (`RECORD_supported_labels.csv`) and the 30 records printed for manual inspection (`INDEP_sample_records.txt`). The released scripts rebuild both from your own copy of the dataset.

## Layout

| Path | Contents |
| --- | --- |
| `cic_audit/scripts/` | PQC-OAV audit: <br>• `common.py` (frozen feature groups, rule detector, fingerprint-disjoint split) <br>• repeated splits, identifiability and two-sample tests <br>• record and frame-level audits, generalisation holdouts <br>• documentation check, independent standard-library re-implementation (`independent_record_check.py`) <br>• record-supported annotation layer, derivative audit, checklist on the NetFlow data |
| `cic_audit/protocol.json`, `protocol.sha256` | Frozen PQC-OAV evaluation protocol (exploratory; frozen after data inspection) |
| `cic_audit/results/` | All PQC-OAV result tables (aggregate); `indep/`, `c2st_extended/` (two-sample tests) and `junaid/` hold the outputs of the corresponding scripts |
| `testbed/scripts/` | TLS client/server (`tlsapp.c`), relay, network and certificate set-up, generators (`gen.py`, `gen_handshake.py`), tshark extractor, planned (`tb_analysis.py`) and exploratory analyses, loss sweep and mixture model, ClientHello capture and transfer test |
| `testbed/protocol/` | `tb_protocol.json` and its SHA-256 (hash-frozen before any model run; not publicly timestamped), `DEVIATIONS.md` |
| `testbed/data/` | Per-session features, session metadata and generator configuration: <br>• `run1`, `run2`: main runs <br>• `hs1`–`hs4`: handshake-only loss runs with per-session drop counters <br>• `ch1`: ClientHello captures (pcap) and dissections of five client stacks |
| `testbed/results/` | Result tables of every testbed analysis |
| `testbed/certs/` | Public certificates used in the runs (no private keys; `make_certs.sh` creates fresh ones) |
| `testbed/goclient/` | Go client used for the ClientHello captures |
| `figures_data/` | `make_figures.py`, all figures (PDF/PNG) and their source data |
| `ENVIRONMENT.txt` | Software versions used |
| `SCRIPT_MAP.md` | Table/figure → script → output file |

## Reproducing

**Everything at once.**

```
sh reproduce_all.sh F M RAW OUT [J [J_NF]]
```

- `F` and `M` are `ml_features_and_labels.csv` and `scenario_manifest.csv` from the CIC release; `RAW` is its `raw_sessions.jsonl`.
- `J` and `J_NF` (optional) are the two files of the Junaid et al. derivative.

The script reruns every analysis into a fresh tree `OUT`. It takes several hours on two CPU cores and does not regenerate traffic. It then runs `testbed/scripts/compare_outputs.py`, which compares every result table (CSV and JSON, including subfolders) cell by cell with the saved results.

Files that are not redistributed, such as the annotation layer (`RECORD_supported_labels.csv`), are reported as "no saved file". Treat downloaded dataset files as untrusted data (keep them outside the repository and run the scripts with `python -I`).

**Individual analyses.** Each script documents its usage in its header. `SCRIPT_MAP.md` gives the script for each table and figure. Every number in the manuscript is either in a file under `cic_audit/results/`, `testbed/results/` or `figures_data/`, or printed by the script that writes that file.

**Testbed analysis from the released per-session features.** This needs no root access and reproduces `testbed/results/` exactly:

```
python testbed/scripts/tb_analysis.py testbed/data/run1 testbed/results/run1 --seeds 10
python testbed/scripts/tb_explore.py  testbed/data/run1 testbed/results/run1 --seeds 10
python testbed/scripts/compare_runs.py testbed/data/run1 testbed/results/run1 testbed/data/run2 testbed/results/run2
```

The loss sweeps, the mixture model and the transfer tests follow in `reproduce_all.sh`.

**Regenerating the testbed traffic.** This needs Linux as root, network namespaces, iptables, tcpdump, tshark, and OpenSSL 3.5.4 built under `/opt/ossl35`. Network timing differs on every run, so regenerated data reproduce the verdicts, not the exact numbers. Set `TB_DIR` to a working directory (default `~/tb`).

```
sh testbed/scripts/netsetup.sh
sh testbed/scripts/make_certs.sh
gcc -O2 -o "$TB_DIR/bin/tlsapp" testbed/scripts/tlsapp.c -I/opt/ossl35/include -L/opt/ossl35/lib -lssl -lcrypto -Wl,-rpath,/opt/ossl35/lib
python3 testbed/scripts/gen.py --out run1 --normal 300 --attack 80 --seed 0
python3 testbed/scripts/extract.py run1 && python3 testbed/scripts/sanity.py run1
```

The other runs use these settings, each followed by `extract.py`:

- **run2:** `--seed 1`.
- **Handshake-only runs** (`gen_handshake.py`):
  - hs1: `--out hs1 --seed 2`
  - hs2: `--out hs2 --legit 0 --baseline 500 --per-rate 800 --seed 3 --rates 0.005,0.01,0.015,0.02,0.03`
  - hs3: `--out hs3 --legit 0 --baseline 500 --per-rate 1000 --seed 4 --rates 0.001,0.002,0.003,0.004`
  - hs4: `--out hs4 --direct --legit 0 --baseline 400 --per-rate 400 --seed 5 --rates 0.005,0.01,0.02` (no relay)
- **Client-stack ClientHellos:** `client_hellos.py ch1 20`. This needs Go 1.24 and the Playwright Chromium build.

## Status of the evidence

- PQC-OAV results are **exploratory**: the data were inspected before the protocol was frozen.
- The testbed plan was **pre-specified and hash-frozen** before any model run (SHA-256 `18c3a341a8c0e6f2be644f8c1955730ae195f7ece14c3a9cba04e1984907bc68`) but was **not publicly timestamped**.
- Post-hoc analyses are labelled as such in the paper and in the script headers.

## Licence

- **Code:** MIT (`LICENSE`).
- **Result tables, figure-source data and figures, testbed data, ClientHello captures and testbed certificates:** CC BY 4.0 (`LICENSE-DATA`).
- **CIC-PQC_OAV and the Junaid et al. derivative:** not included; they remain subject to their owners' terms.

## Citation

See `CITATION.cff`. Until the paper is published, cite the repository URL.
