#!/usr/bin/env sh
# Downloads the trained models and the demo catalogue from this repo's release into assets/.
# Works out of the box with the GitHub command line tool (gh).
set -e
rm -rf assets && mkdir -p assets
gh release download demo-v1 --repo Iliya-Valizadeh/retail-search-ranking --pattern assets.zip --output assets/assets.zip
cd assets && echo "$(cat ../scripts/assets.sha256)  assets.zip" | sha256sum -c - && unzip -q assets.zip && rm assets.zip
