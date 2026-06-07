# Data

This strategy was originally researched on **NIFTY BANK index option-chain
data** covering **July 2023 – December 2023** (call and put option chains plus
the underlying index from `yfinance`).

That raw vendor data is **not redistributed here**. Instead, the repository
ships a **synthetic option-chain generator** (`options_strategy.data`) that
produces a dataset with the same schema and statistical structure, so the
entire pipeline — preprocessing, feature engineering, model training, and
backtesting — runs end-to-end out of the box with no external downloads.

## Schema

Each row is one option contract on one trading day:

| Column            | Description                                        |
|-------------------|----------------------------------------------------|
| `date`            | Trading date                                       |
| `option_type`     | `CE` (call) or `PE` (put)                          |
| `strike`          | Strike price                                       |
| `close`           | Option close price                                 |
| `open`,`high`,`low`| Option OHLC                                       |
| `volume`          | Contracts traded                                   |
| `open_interest`   | Open interest                                       |
| `change_in_oi`    | Day-over-day change in open interest               |
| `underlying_close`| NIFTY BANK index close for that day                |
| `days_to_expiry`  | Calendar days to expiry                            |

## Using your own data

Drop real CSVs into `data/` matching the schema above and load them instead of
the generator. See `options_strategy/data.py` for the expected column names.
