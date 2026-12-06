# Baseline error analysis

This report uses the committed baseline output `matches_baseline.csv` and evaluates only A IDs present in `sample_key.csv`. A pre-threshold query at cosine 0.0 was used to separate candidate-generation misses from scorer/threshold misses.

## Summary

- Sample A IDs: 2500; true pairs: 1649; baseline predictions: 1321; FP: 186; FN: 514.
- Candidate-generation recall: 1563/1649 = 0.9478; true pairs never reaching the scorer: 86 (0.0522).
- Candidate query: 5,755,002 shared-name pairs over 2,500 sampled A rows; 12 sampled A rows had no shared candidate; elapsed 7.26s.

## Cause groups and general fixes

| Error | Cause | Count | General fix |
|---|---|---:|---|
| FP | highly similar/common name with little disambiguating evidence (`ambiguous_name_collision`) | 0 | Use rare-token and structured-field blocking plus a calibrated pair model; do not accept name similarity alone for common names. |
| FP | name match where both records lack useful fields (`incomplete_disambiguation`) | 0 | Keep missingness explicit and require stronger name evidence for low-information records; use duplicate-aware assignment only when justified by the key structure. |
| FP | normalization makes distinct spellings look nearly identical (`normalization_collision`) | 0 | Retain multiple name views (raw-token, conservative normalized, and transliteration/abbreviation views) and let structured evidence disambiguate them. |
| FP | near-duplicate name with a present field conflict (`structured_conflict`) | 136 | Add missing-aware jurisdiction/city/year features and train hard negatives so a name-only collision is rejected when reliable fields disagree. |
| FN | true pair reaches the scorer but falls below the fixed cosine cutoff (`name_below_threshold`) | 8 | Replace the single cutoff with a trained missing-aware score using token overlap, edit/character variants, and field agreement; calibrate on grouped validation. |
| FN | true pair shares no indexed character n-gram (`no_char_candidate`) | 63 | Union character retrieval with exact structured blocks and token/rare-token blocks so the scorer can see pairs with aliases or very short names. |
| FN | name variation but strong structured agreement (`structured_name_variation`) | 393 | Use structured fields as candidate-generation evidence and features, while learning abbreviation/legal-suffix transformations from training pairs instead of memorizing values. |
| FN | short, blank, or very low-information name (`weak_or_missing_name`) | 0 | Use registry/address/city/year blocks and a separate high-precision rule/model for records with missing or weak names. |

## False positives — 50 sampled baseline predictions (50 examples)

| # | A ID | B ID | cosine | A name | B name | jurisdiction | city | year | name shape |
|---:|---|---|---:|---|---|---|---|---|---|
| 1 | A025265 | B004876 | 1.0000 | Oriel Imports Fasteners Pte Ltd | Oriel Imports Fasteners Pte Ltd | - | Singapore | 2013/ | same_tokens|
| 2 | A035605 | B039323 | 0.8392 | Xanoss Brothers Forgings LLC | Xanoss Brothers Foods Private Limited | - | Chennai | 2007/ | partial_tokens|
| 3 | A023716 | B032610 | 0.9357 | praszon  group alloys sa | PRASZON GROUP ALLOYS S.A | jurisdiction |  | 2004/ | partial_tokens|
| 4 | A015541 | B019470 | 1.0000 | Gradient  and Sons Capital GMBH | Gradient  and Sons Capital GMBH |  / conflict:jurisdiction;city | Rotterdam | - | same_tokens|
| 5 | A000930 | B015345 | 0.9738 | YORAVI INTERNATIONAL ENTERPRISES CORP | Yoravi International Enterprises CORPORATION | - | Phoenix | /1954 | partial_tokens|
| 6 | A001905 | B048498 | 0.8356 | Hirayx Steel LTD | HIRAYX STEEL LIMITED | - | Birmingham | 1999/ | partial_tokens|
| 7 | A000758 | B014020 | 0.9195 | Hiraoda Pharmaceuticals Pte Ltd | niraoda pharmaceuticals pte ltd | jurisdiction | SIN | - | partial_tokens|
| 8 | A013730 | B031991 | 1.0000 | Harbour Allied Ceramics N.V. | Harbour Allied Ceramics N.V |  / conflict:city;year | EIN | 1985/1956 | same_tokens|
| 9 | A028821 | B003550 | 0.8220 | Lorard Exports Castings Pte. Ltd. | YORARD EXPORTS CASTINGS PTE LTD | - | Singapore | 1975/ | partial_tokens|
| 10 | A015254 | B048466 | 0.8756 | HALOSS BROS. AGRO KK | Faloss Bros Agro KK | jurisdiction | FUK | /1990 | partial_tokens|
| 11 | A036206 | B034427 | 1.0000 | Belesh & Co Electronics LLC. | Belesh & Co Electronics LLC |  / conflict:jurisdiction;city | Chicago | - | same_tokens|
| 12 | A016955 | B041428 | 0.8137 | Solstice Fisheries Co Ltd | Solstice Finance Limited | - | Fukuoka | - | partial_tokens|
| 13 | A021229 | B012786 | 0.8511 | Niraara Alloys LLC | hiraara alloys llc | jurisdiction | DUB | /1965 | partial_tokens|
| 14 | A043251 | B047588 | 1.0000 | Vikreen International Pharmaceuticals Limited | Vikreen International Pharmaceuticals Limited |  / conflict:jurisdiction;city;year | Ahmedabad | 1980/1961 | same_tokens|
| 15 | A003340 | B047997 | 0.8056 | Gautara  Castings Co Ltd | Gautara Cables Limited | - | Yokohama | 2014/ | partial_tokens|
| 16 | A009796 | B018991 | 0.8486 | Zalara Enterprises Pte Ltd | Halara Enterprises Pte Ltd | jurisdiction;city | Singapore | /1972 | partial_tokens|
| 17 | A001966 | B001650 | 1.0000 | Faluna Textiles Private Limited | Faluna Textiles Private Ltd | jurisdiction / conflict:city | Hyderabad | /1983 | partial_tokens|
| 18 | A040977 | B027813 | 0.8046 | Sanjivani National Ceramics SA | Sanjivani National Holdings SARL | - | Birmingham | - | partial_tokens|
| 19 | A003968 | B002360 | 0.8395 | CHANDRIKA ALLIED BEARINGS AKTIENGESELLSCHAFT | CHANDRIKA ALLIED ADHESIVES AKTIENGESELLSCHAFT | jurisdiction | Stuttgart | 2016/ | partial_tokens|
| 20 | A005815 | B030936 | 1.0000 | Xanzon and Sons Paper Pte. Ltd. | Xanzon and Sons Paper Pte. Ltd. |  / conflict:jurisdiction;city | Abu Dhabi | /2016 | same_tokens|
| 21 | A006149 | B019016 | 0.8002 | Bluestone Allied Systems Limited | Bluestone Allied Seeds Pte. Ltd. | - | Singapore | 1959/ | partial_tokens|
| 22 | A033786 | B039087 | 0.8383 | Joruna Holdings Aktiengesellschaft | YASHUNA HOLDINGS AKTIENGESELLSCHAFT | jurisdiction | Munchen | 2001/ | partial_tokens|
| 23 | A013892 | B011196 | 1.0000 | Belust Imports Fasteners SA | Belust Imports Fasteners SA |  / conflict:city | Bengaluru | 1969/ | same_tokens|
| 24 | A023781 | B038937 | 0.8276 | Corith National Capital PTE. LTD. | yorith national capital pte ltd | jurisdiction | Singapore | 1969/ | partial_tokens|
| 25 | A015377 | B025453 | 1.0000 | Tejaswan United Castings PLC | tejaswan united castings plc |  / conflict:jurisdiction | Houston | /1998 | same_tokens|
| 26 | A049765 | B010992 | 0.8219 | Mahenavi Overseas Forgings Limited | mahenavi overseas fisheries limited | jurisdiction | Sheffield | /1969 | partial_tokens|
| 27 | A018791 | B013141 | 1.0000 | Rafter Group Agro Pte. Ltd. | RAFTER GROUP AGRO PTE LTD |  / conflict:jurisdiction;city | Singapore | - | same_tokens|
| 28 | A003669 | B033468 | 0.8199 | Itheen Exports Cables Sarl | Itheen Exports Textiles Sarl | jurisdiction |  | 1965/ | partial_tokens|
| 29 | A020781 | B009602 | 1.0000 | TORORN INTL. CHEMICALS PTE. LTD. | Tororn Intl. Chemicals Pte Ltd |  / conflict:jurisdiction |  | /2007 | same_tokens|
| 30 | A038144 | B000459 | 0.8196 | Peleen & Co Holdings PTE LTD | Beleen & Co Holdings Pte. Ltd. | jurisdiction | Singapore | /2024 | partial_tokens|
| 31 | A023960 | B035595 | 1.0000 | Pelwan Allied Forgings PTE. LTD. | pelwan allied forgings pte. ltd. |  / conflict:city | Singapore | /2006 | same_tokens|
| 32 | A004518 | B039098 | 0.8191 | Varorn Exports Polymers B.V. | Varorn Exports Fasteners B.V. | jurisdiction |  | /1954 | partial_tokens|
| 33 | A028445 | B011394 | 1.0000 | Ulmesh Seeds SARL | Ulmesh Seeds SARL |  / conflict:jurisdiction | Chicago | 1958/ | same_tokens|
| 34 | A040977 | B020723 | 0.8061 | Sanjivani National Ceramics SA | Sanjivani National Bearings plc | jurisdiction | Birmingham | - | partial_tokens|
| 35 | A029331 | B031460 | 1.0000 | Hirayer Holdings Ltda | Hirayer Holdings Ltda |  / conflict:jurisdiction;city | Rotterdam | /1970 | same_tokens|
| 36 | A041733 | B038876 | 0.8058 | Noresh Allied Minerals KK | Coresh Allied Minerals KK | jurisdiction | Nagoya | /1996 | partial_tokens|
| 37 | A034736 | B026737 | 1.0000 | Prakash and Sons Marine Pte. Ltd. | PRAKASH AND SONS MARINE PTE LTD | year / conflict:jurisdiction;city | Singapore | 1959/1959 | same_tokens|
| 38 | A037750 | B019546 | 1.0000 | Bharwan Group Inds. AG | BHARWAN GROUP INDS. AG |  / conflict:jurisdiction | Eindhoven | 2007/ | same_tokens|
| 39 | A038062 | B015140 | 1.0000 | Norika Imports Polymers Co., Ltd. | NORIKA IMPORTS POLYMERS CO. LTD |  / conflict:jurisdiction | FUK | 1983/ | same_tokens|
| 40 | A042432 | B043035 | 1.0000 | Lororn Technologies Pte. Ltd. | Lororn Technologies Pte Limited |  / conflict:jurisdiction;city | Singapore | /1968 | partial_tokens|
| 41 | A045430 | B039437 | 1.0000 | Dhanard Trading PLC | Dhanard Trading PLC |  / conflict:city | Tokyo | 1998/ | same_tokens|
| 42 | A047608 | B035919 | 1.0000 | Arika Paper S.A | ARIKA PAPER S.A |  / conflict:jurisdiction;city | Belo Horizonte | /1965 | same_tokens|
| 43 | A004126 | B040587 | 1.0000 | Gautesh and Sons Foods FZE | Gautesh and Sons Foods Fze |  / conflict:jurisdiction | Lyon | 1986/ | same_tokens|
| 44 | A016605 | B013889 | 1.0000 | Greenfield Castings Co., Ltd. | GREENFIELD CASTINGS CO LTD |  / conflict:jurisdiction;city | Nagoya | /1963 | same_tokens|
| 45 | A016766 | B034170 | 1.0000 | Summit Solutions Pte Ltd | Summit Solutions Pte Ltd | jurisdiction / conflict:year | Singapore | 1966/1971 | same_tokens|
| 46 | A017781 | B040292 | 1.0000 | Redwood Global Chemicals B.V. | redwood global chemicals b.v |  / conflict:jurisdiction;year | Fukuoka | 2005/1996 | same_tokens|
| 47 | A021134 | B005799 | 1.0000 | Prakash Global Timber SARL | PRAKASH GLOBAL TIMBER SARL |  / conflict:city;year | Toulouse | 1986/2024 | same_tokens|
| 48 | A021134 | B032762 | 1.0000 | Prakash Global Timber SARL | Prakash Global Timber SARL |  / conflict:jurisdiction;city;year | Toulouse | 1986/2024 | same_tokens|
| 49 | A023263 | B035111 | 1.0000 | Galith Allied Systems Pte. Ltd. | Galith Allied Systems Pte. Ltd. |  / conflict:jurisdiction;year | Bengaluru | 1986/1990 | same_tokens|
| 50 | A027644 | B044934 | 1.0000 | Varwan United Metals Limited | Varwan United Metals Limited |  / conflict:jurisdiction;city;year | Glasgow | 2005/1996 | same_tokens|

- `ambiguous_name_collision`: Use rare-token and structured-field blocking plus a calibrated pair model; do not accept name similarity alone for common names.
- `incomplete_disambiguation`: Keep missingness explicit and require stronger name evidence for low-information records; use duplicate-aware assignment only when justified by the key structure.
- `normalization_collision`: Retain multiple name views (raw-token, conservative normalized, and transliteration/abbreviation views) and let structured evidence disambiguate them.
- `structured_conflict`: Add missing-aware jurisdiction/city/year features and train hard negatives so a name-only collision is rejected when reliable fields disagree.

## False negatives — 50 sampled true pairs (50 examples)

| # | A ID | B ID | cosine | A name | B name | jurisdiction | city | year | name shape |
|---:|---|---|---:|---|---|---|---|---|---|
| 1 | A015338 | B049869 | 0.0592 | Erizon and Sons Alloys KK | Toravi United Solutions KK | - | Tokyo | 1964/ | partial_tokens|
| 2 | A000930 | B034658 | 0.0000 | YORAVI INTERNATIONAL ENTERPRISES CORP | Lorind Brothers Glass Corporation | - | Manchester | /1983 | different_tokens|
| 3 | A019148 | B047086 | 0.0345 | Yashoda and Sons Polymers Pte. Ltd. | Galura & Co Resins Pte. Ltd. | jurisdiction;year | Singapore | 1978/1978 | partial_tokens|
| 4 | A002587 | B008128 | 0.0000 | Gautara Minerals Pte. Ltd. |  | jurisdiction;year | Singapore | 1982/1982 | missing_name|
| 5 | A009642 | B030851 | 0.0869 | Ulmuna and Sons Motors Co Ltd | LORIND EXPORTS FASTENERS CO LTD | - | Osaka | - | partial_tokens|
| 6 | A000935 | B028416 | 0.0000 | Eriesh & Co Solutions FZE | Ulmura Fisheries Fze | jurisdiction;city | Dubai | /1989 | partial_tokens|
| 7 | A022282 | B049507 | 0.0472 | Fennel Overseas Holdings Private Limited | Zenith  Resins Private Limited | jurisdiction / conflict:city | HYD | 1988/ | partial_tokens|
| 8 | A007542 | B011365 | 0.0000 |  | Bharan & Sons Steel Ltda | jurisdiction | Belo Horizonte | - | missing_name|
| 9 | A022417 | B025763 | 0.4826 | VARORN O/S CASTINGS P LTD | Varorn Overseas Castings Private Limited | - | Surat | /1972 | partial_tokens|
| 10 | A001326 | B021476 | 0.0000 | Lorara Exports Adhesives BV | Quinesh Overseas Power B.V. | jurisdiction;year | Eindhoven | 1962/1962 | different_tokens|
| 11 | A008456 | B003362 | 0.0496 | Yashard Group Minerals KK | Chiteen United Resins KK | jurisdiction | FUK | 1967/ | partial_tokens|
| 12 | A008925 | B004455 | 0.0000 |  | Quineen Bearings Pvt. Ltd. | jurisdiction;city;year | Surat | 1972/1972 | missing_name|
| 13 | A014383 | B023896 | 0.4974 | Clearwater Global Pigmnets KK | clearwater global pigments kabushiki kaisha |  / conflict:city | Yokohama | 2013/ | partial_tokens|
| 14 | A001335 | B033798 | 0.0000 | Faluna Brothers Electronics NV | Ember & Co Capital N.V. | jurisdiction;city;year | Utrecht | 1959/1959 | different_tokens|
| 15 | A033272 | B007459 | 0.0525 | RAVZON ENGINEERING FZE | Helios Exorts Engg FZE | jurisdiction;city | Dubai | /2016 | partial_tokens|
| 16 | A015765 | B037375 | 0.0000 | Joross Global Fisheries Limited |  | jurisdiction;city;year | Birmingham | 1962/1962 | missing_name|
| 17 | A010903 | B008141 | 0.4977 | Jororn Cables Pte Ltd | JORORN CCABLES PTE LTD | - | Singapore | /1983 | partial_tokens|
| 18 | A003128 | B043263 | 0.0000 | BHARITH TRADING LTDA | Solyer Brothers Motors Ltda | jurisdiction;city | Sao Paulo | 1970/ | partial_tokens|
| 19 | A034837 | B047384 | 0.0563 | Eriorn International Packaging KK | wenzon international chemicals kk | jurisdiction;city;year | Fukuoka | 2000/2000 | partial_tokens|
| 20 | A015954 | B049444 | 0.0000 |  | Draan Metals Incorrporated | jurisdiction;year | SEA | 1987/1987 | missing_name|
| 21 | A006128 | B037989 | 0.5129 | Halorn Imports Chem. Fze | HALORN IMPORTS CHEMICALS F.Z.E. |  / conflict:city | Abu Dhabi | - | partial_tokens|
| 22 | A004133 | B040294 | 0.0000 | Halith Global Technologies SARL | Chitika & Sons Bearings SARL | jurisdiction;city;year | Toulouse | 1966/1966 | partial_tokens|
| 23 | A025254 | B048599 | 0.0633 | Silverline and Co Shipping FZE | Raveen Imports Engg. FZE | jurisdiction;year | Abu Dhabi | 1999/1999 | partial_tokens|
| 24 | A020485 | B035910 | 0.0000 | Arell  vOerseas Minerals LLC |  | jurisdiction;city | Abu Dhabi | /2014 | missing_name|
| 25 | A002054 | B024710 | 0.5179 | Torika Exports Polymers Aktiengesellschaft | Torika Exports Polymers A.G. | - |  | /1979 | partial_tokens|
| 26 | A004354 | B026403 | 0.0000 | Chiteen Granite FZE | Ember Groupp Pigments FZE | jurisdiction;city;year | Abu Dhabi | 1985/1985 | partial_tokens|
| 27 | A047162 | B003853 | 0.0789 | Itheen & Co Textiles SARL | GOKUL BROTHERS CABLES SARL | jurisdiction;city | Marseille | - | partial_tokens|
| 28 | A029108 | B049445 | 0.0000 | Mahenzon Capital Fze |  | jurisdiction;year | Abu Dhabi | 1969/1969 | missing_name|
| 29 | A011322 | B001183 | 0.5470 | Erizon  Overseas Pigments KK | erizon o/s pigments k.k. |  / conflict:city | NAG | /2017 | partial_tokens|
| 30 | A004667 | B019831 | 0.0000 | Tessera Global Granite GmbH | Bhaross United Packaging gmbh | jurisdiction;city;year | Koln | 1994/1994 | partial_tokens|
| 31 | A024724 | B008326 | 0.1856 | Galara and Co Timber Pte Ltd | Quoin International Timber Pte Limited | jurisdiction;city | Singapore | 2013/ | partial_tokens|
| 32 | A038733 | B040128 | 0.0000 |  | hiraell & co granite gmbh | jurisdiction;city | Berlin | 2016/ | missing_name|
| 33 | A044126 | B016498 | 0.5552 | Norura and Sons Engineering Limited | Norura & Sons Engg. Ltd | - |  | 2000/ | partial_tokens|
| 34 | A004962 | B007103 | 0.0000 | Noruna Group Granite K.K. | Quoin Allied Foods KK | jurisdiction;city;year | Nagoya | 1956/1956 | different_tokens|
| 35 | A032721 | B023287 | 0.2318 | Yarrow Imports Packaging S.A. | Yarrwo  Imports Packaging SA | jurisdiction | Curitiba | /1986 | partial_tokens|
| 36 | A042337 | B000942 | 0.0000 |  | LORIND EXPORTS MOTORS LIMITED | jurisdiction | Bristol | 1966/ | missing_name|
| 37 | A046331 | B026624 | 0.5838 | Prasan Exports Infrastrucutre LLC | Prasan Exports Infrastructure LLC | - | Abu Dhabi | 2020/ | partial_tokens|
| 38 | A005280 | B026980 | 0.0000 | Dhanoda Exports Bearings Ltda | Quinust Ceramics Ltda | jurisdiction | Sao Paulo | 1975/ | partial_tokens|
| 39 | A028293 | B014820 | 0.2880 | Chitust  Timber FZE | Chitus Timber F.Z.E. | jurisdiction;year | Abu Dhabi | 1988/1988 | partial_tokens|
| 40 | A043956 | B007623 | 0.0000 | Bharara Glass Private Limited |  | city;year | Pune | 2013/2013 | missing_name|
| 41 | A031394 | B002537 | 0.5943 | Pelan International Finance AG | Pelan Intl. FFinance AG | - | Dusseldorf | 1979/ | partial_tokens|
| 42 | A005562 | B041161 | 0.0000 | FALIND EXPORTS GLASS LLC | Dhanith International Pharma LLC | jurisdiction | Houston | 1995/ | partial_tokens|
| 43 | A026503 | B019426 | 0.2899 | JORITH IMPORTS FISHERIES KK | Joriht Imports Fisheries K.K. | jurisdiction;city;year | Fukuoka | 2000/2000 | partial_tokens|
| 44 | A034864 | B014760 | 0.6388 | Aravind Imports Adhesives PTE LTD | Aravind Import Adhesives Pte Ltd | - | Singapore | 1977/ | partial_tokens|
| 45 | A005828 | B005315 | 0.0000 | Maplecroft Alloys Pte Limited | Stonebridge & Co Shipping Pte Limited | - | Singapore | 2021/ | partial_tokens|
| 46 | A014859 | B007830 | 0.3124 | Shantara Global Minerals Plc | Shantraa Global Minerals Plc | jurisdiction | London | 1985/ | partial_tokens|
| 47 | A029905 | B033561 | 0.6626 | Falell Technologies KK | FALELL TECHNOLOGIE KK | - | Yokohama | /1961 | partial_tokens|
| 48 | A006289 | B025145 | 0.0000 | Kritiith  Overseas Pigments Pte Ltd | Haloss International Ceramics Pte Ltd | jurisdiction;city;year | Singapore | 2016/2016 | partial_tokens|
| 49 | A035138 | B009556 | 0.3218 | CHITUNA O/S CABLES KK | CHITUNA OVERESAS CABLES KABUSHIKI KAISHA | jurisdiction;year / conflict:city | FUK | 1985/1985 | partial_tokens|
| 50 | A005122 | B020817 | 0.6656 | Nirayer  & Co Engineering Pte Ltd | Nirayer & Co Engg Pte Ltd |  / conflict:city | Singapore | 1964/ | partial_tokens|

- `name_below_threshold`: Replace the single cutoff with a trained missing-aware score using token overlap, edit/character variants, and field agreement; calibrate on grouped validation.
- `no_char_candidate`: Union character retrieval with exact structured blocks and token/rare-token blocks so the scorer can see pairs with aliases or very short names.
- `structured_name_variation`: Use structured fields as candidate-generation evidence and features, while learning abbreviation/legal-suffix transformations from training pairs instead of memorizing values.
- `weak_or_missing_name`: Use registry/address/city/year blocks and a separate high-precision rule/model for records with missing or weak names.

## Interpretation

The candidate-recall number is an upper bound for this baseline's scorer: every true pair absent from the pre-threshold character index is an unavoidable FN until another blocking route is added. For reached pairs, the remaining FNs are caused by the fixed cosine decision threshold or weak name evidence. The proposed fixes are intentionally model/blocking changes that generalize across records, not row-specific exceptions.

Diagnostic wall time: 10.65s.
