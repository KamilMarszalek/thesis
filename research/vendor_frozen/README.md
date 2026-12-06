# vendor_frozen

Kopie referencyjne kodu spoza repozytorium, który kod `research/thesis_experimental_study` (oraz
`research/tcn_input_ablation`, `research/tcn_l24_final_2026`) ładuje spod ścieżek bezwzględnych
(`C:/Users/kamil/.codex/...`). Te pliki **nie są importowane**: kod zamrożony nadal czyta oryginały, a tutaj
zachowany jest ich stan bajt w bajt, ze źródłem i sha256 w `MANIFEST.json`.

Poza gitem (tylko SHA w plikach FREEZE badania): artefakty replikacji
`xsec_tcn_l24_control_completion_replication1` (2,6 GB), `50b8/artifacts/forward1`,
`forward_monthly_score_builder0`, `forward_append_only_semantics_repair0`, oryginalny plik regime w worktree
`tcn_ranknet` oraz dane `data/raw`, `data/processed`.

`forward_shadow.py` zawiera stałą `SCRATCH` wskazującą katalog tymczasowy sesji; używa jej tylko tryb `--dry`
bramek. Plik jest zamrożony hashem, więc stała pozostaje bez zmian.
