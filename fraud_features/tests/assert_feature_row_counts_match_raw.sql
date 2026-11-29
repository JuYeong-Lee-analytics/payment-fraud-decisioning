-- Fails (returns a row) if a feature table lost or duplicated transactions.
{% set models = ['fct_velocity', 'fct_entity_sharing', 'fct_features'] %}
with raw as (select count(*) as n from {{ source('raw', 'train_transaction') }})
{% for m in models %}
select '{{ m }}' as model, raw.n as raw_rows, f.n as model_rows
from raw cross join (select count(*) as n from {{ ref(m) }}) f
where raw.n <> f.n
{{ "union all" if not loop.last }}
{% endfor %}
