-- device / network info, present for ~24% of transactions
select * from {{ source('raw', 'train_identity') }}
