-- Final model input: one row per transaction.
-- raw transaction columns (all 339 V) + identity + point-in-time features.
-- V reduction is a modeling choice made in Python (configs/v_selected.yaml), not fixed here:
-- reducing to 138 dropped v258 (exp-02's top feature) and lowered PR-AUC (exp-03).
{{ config(indexes=[
    {'columns': ['transactionid'], 'unique': True},
    {'columns': ['day']},
]) }}

select
    t.transactionid,
    t.isfraud,
    t.transactiondt,
    t.day,
    t.transactionamt, t.productcd,
    t.card1, t.card2, t.card3, t.card4, t.card5, t.card6,
    t.addr1, t.addr2, t.dist1, t.dist2,
    t.p_emaildomain, t.r_emaildomain,
    {%- for n in range(1, 15) %} t.c{{ n }},{% endfor %}
    {%- for n in range(1, 16) %} t.d{{ n }},{% endfor %}
    {%- for n in range(1, 10) %} t.m{{ n }},{% endfor %}
    {%- for n in range(1, 340) %} t.v{{ n }},{% endfor %}
    (i.transactionid is not null) as has_identity,
    {%- for n in range(1, 39) %} i.{{ "id_%02d" % n }},{% endfor %}
    i.devicetype, i.deviceinfo,
    v.card1_n_1h, v.card1_amt_1h, v.card1_n_24h, v.card1_amt_24h, v.card1_n_7d, v.card1_amt_7d,
    v.card1_secs_since_prev,
    v.uid_n_1h, v.uid_amt_1h, v.uid_n_24h, v.uid_amt_24h, v.uid_n_7d, v.uid_amt_7d,
    v.uid_secs_since_prev, v.uid_n_prior, v.uid_amt_ratio_to_mean,
    e.device_n_users_before
from {{ ref('stg_transactions') }} t
left join {{ ref('stg_identity') }} i using (transactionid)
join {{ ref('fct_velocity') }} v using (transactionid)
join {{ ref('fct_entity_sharing') }} e using (transactionid)
