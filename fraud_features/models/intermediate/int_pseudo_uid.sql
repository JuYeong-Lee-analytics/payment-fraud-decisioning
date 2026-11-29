-- Approximate user id (no real user id in the data): card + billing region + card start day.
-- card start day = day - d1 (d1 ~ days since the card was first seen; community convention, not official).
select
    transactionid,
    card1::text || '_' || coalesce(addr1::text, 'na') || '_'
        || coalesce((day - floor(d1))::int::text, 'na') as uid
from {{ ref('stg_transactions') }}
