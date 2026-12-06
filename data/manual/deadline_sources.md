# 2025-26 trade deadline files (for the real-trades backtest)

| File | Source | How it was made |
|---|---|---|
| `deadline_trades_2025-26.csv` | Basketball-Reference 2025-26 transactions page (saved 2026-12-06) | ChatGPT draft, one row per asset; checked and corrected against the saved page: 29 trades (Oct 21, 2025 to Feb 5, 2026), `waived_after_trade` checked against BBRef waiver entries within 14 days, `bbref_id` taken from the page's player links. Jessup and Latavious Williams were unsigned draft rights. |
| `salaries_2025-26_spotrac.csv` | Spotrac "2025 NBA Cap Hit Rankings" page (saved 2026-12-06) | Parsed: 450 players on rosters at season end, 2025-26 cap hit. Team = team at season end. |
| `salaries_2025-26_supplement.csv` | ChatGPT with sources (mostly SalarySwish) | The 18 traded players missing from the Spotrac page (waived or released later). Minimum amounts checked against known 2025-26 minimum cap hits. Two-way players count $0 against the cap. |

Pick protections and original owners are incomplete (blank where unconfirmed); round counts are complete.
