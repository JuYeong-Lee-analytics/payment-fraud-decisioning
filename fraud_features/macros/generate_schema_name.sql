{# Use the folder's +schema as-is (staging, features...) instead of dbt's default "analytics_staging".
   var schema_suffix: the leakage test builds a copy into staging_leaktest, features_leaktest, ... #}
{% macro generate_schema_name(custom_schema_name, node) -%}
    {{ (custom_schema_name if custom_schema_name else target.schema) ~ var('schema_suffix', '') }}
{%- endmacro %}
