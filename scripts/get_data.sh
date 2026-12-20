#!/usr/bin/env sh
# Downloads Amazon's Shopping Queries Dataset (ESCI), Apache 2.0, from its official repo
# github.com/amazon-science/esci-data. About 1.2 GB.
set -e
mkdir -p data
base=https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset
curl -L -o data/esci_examples.parquet "$base/shopping_queries_dataset_examples.parquet"
curl -L -o data/esci_products.parquet "$base/shopping_queries_dataset_products.parquet"
