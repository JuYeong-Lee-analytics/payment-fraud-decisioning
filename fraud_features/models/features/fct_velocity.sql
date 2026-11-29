-- Velocity features per card (card1) and pseudo user (uid), using ONLY earlier transactions.
-- Time windows: RANGE over transactiondt (seconds) with EXCLUDE CURRENT ROW.
-- Order-based features (lag, running mean, row_number): frame ends at 1 PRECEDING / previous row.
{% set keys = ['card1', 'uid'] %}
{% set windows = [('1h', 3600), ('24h', 86400), ('7d', 604800)] %}

with tx as (
    select t.transactionid, t.transactiondt, t.transactionamt, t.card1, u.uid
    from {{ ref('stg_transactions') }} t
    join {{ ref('int_pseudo_uid') }} u using (transactionid)
)

select
    transactionid,
{%- for key in keys %}
  {%- for name, sec in windows %}
    count(*) over w_{{ key }}_{{ name }}                          as {{ key }}_n_{{ name }},
    coalesce(sum(transactionamt) over w_{{ key }}_{{ name }}, 0)  as {{ key }}_amt_{{ name }},
  {%- endfor %}
    transactiondt - lag(transactiondt) over o_{{ key }}           as {{ key }}_secs_since_prev,
{%- endfor %}
    row_number() over o_uid - 1                                   as uid_n_prior,
    transactionamt / nullif(avg(transactionamt) over (
        partition by uid order by transactiondt, transactionid
        rows between unbounded preceding and 1 preceding), 0)    as uid_amt_ratio_to_mean
from tx
window
{%- for key in keys %}
  {%- for name, sec in windows %}
    w_{{ key }}_{{ name }} as (partition by {{ key }} order by transactiondt
        range between {{ sec }} preceding and current row exclude current row),
  {%- endfor %}
    o_{{ key }} as (partition by {{ key }} order by transactiondt, transactionid){{ "," if not loop.last }}
{%- endfor %}
