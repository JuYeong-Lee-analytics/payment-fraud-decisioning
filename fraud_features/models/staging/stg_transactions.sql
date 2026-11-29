-- raw transactions + day index (TransactionDT is seconds from an unknown reference point)
-- var cutoff_day: used only by the leakage test (drop all rows after that day)
select
    *,
    floor(transactiondt / 86400)::int as day
from {{ source('raw', 'train_transaction') }}
{% if var('cutoff_day', none) is not none %}
where floor(transactiondt / 86400)::int <= {{ var('cutoff_day') }}
{% endif %}
