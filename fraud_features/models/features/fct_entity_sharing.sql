-- How many DIFFERENT pseudo users used this device BEFORE this transaction.
-- device = model + OS + browser + screen (identity rows only).
-- Email domain and billing region were tried and dropped: too coarse (gmail.com / one region is shared
-- by 50+ users for ~95% of rows), so they carry no sharing signal.
-- Postgres has no count(distinct) over a window, so:
--   1) flag the first transaction of each (entity, uid) pair
--   2) running sum of that flag over EARLIER rows of the entity (frame ends at 1 PRECEDING)
{% set entities = {
    'device': "nullif(concat_ws('|', i.deviceinfo, i.id_30, i.id_31, i.id_33), '')",
} %}

with tx as (
    select
        t.transactionid, t.transactiondt, u.uid,
        {%- for name, expr in entities.items() %}
        {{ expr }} as {{ name }}_key{{ "," if not loop.last }}
        {%- endfor %}
    from {{ ref('stg_transactions') }} t
    join {{ ref('int_pseudo_uid') }} u using (transactionid)
    left join {{ ref('stg_identity') }} i using (transactionid)
),

flagged as (
    select
        *,
        {%- for name in entities %}
        (row_number() over (partition by {{ name }}_key, uid
                            order by transactiondt, transactionid) = 1)::int as {{ name }}_first{{ "," if not loop.last }}
        {%- endfor %}
    from tx
)

select
    transactionid,
    {%- for name in entities %}
    case when {{ name }}_key is not null then
        coalesce(sum({{ name }}_first) over (
            partition by {{ name }}_key order by transactiondt, transactionid
            rows between unbounded preceding and 1 preceding), 0)
    end as {{ name }}_n_users_before{{ "," if not loop.last }}
    {%- endfor %}
from flagged
