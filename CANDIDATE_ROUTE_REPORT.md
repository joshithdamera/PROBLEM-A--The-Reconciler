# Candidate route experiment

This is a DEV-only candidate-generation experiment. Production matcher logic was not changed.

DEV rows: 1,800; labeled true pairs: 1,189; shared char-index build: 1.934s.
Current candidate stage (shared index + current route) was 2.402s; extended stage was 5.755s.
Extended generation stage elapsed 3.820s; delta over the current route call 3.352s; budget pass: True.

## Route metrics

| Route | Candidate pairs | Mean/A | Recall | Added recall vs current | Time (s) | Recall if removed | Recall lost if removed |
|---|---:|---:|---:|---:|---:|---:|---:|
| current | 41,172 | 22.9 | 0.9411 | 0.0000 | 0.468 | 0.9765 | 0.0000 |
| rare_token | 215,250 | 119.6 | 0.9235 | 0.0101 | 0.731 | 0.9765 | 0.0000 |
| jurisdiction_city | 181,775 | 101.0 | 0.1733 | 0.0076 | 0.520 | 0.9697 | 0.0067 |
| jurisdiction_year | 40,000 | 22.2 | 0.3179 | 0.0135 | 0.484 | 0.9680 | 0.0084 |
| jurisdiction_prefix | 123,247 | 68.5 | 0.8015 | 0.0109 | 0.506 | 0.9739 | 0.0025 |
| empty_jurisdiction_city_year | 52 | 0.0 | 0.0034 | 0.0008 | 0.467 | 0.9765 | 0.0000 |
| registry_ref | 101 | 0.1 | 0.0849 | 0.0059 | 0.052 | 0.9731 | 0.0034 |
| adaptive_topk | 169,846 | 94.4 | 0.8528 | 0.0109 | 0.510 | 0.9756 | 0.0008 |
| **union** | **582,765** | **323.8** | **0.9765** | **0.0353** | **3.820** | — | — |

The leave-one-out columns remove one complete route from the union and recompute recall. They are the marginal contribution of a route after accounting for overlap with all other routes.

## Registry relation

`{'enabled': True, 'transform': 'strip_leading_letters', 'support': 101, 'agreement': 1.0, 'evaluations': [(0.0, 101, 'normalized_exact'), (1.0, 101, 'strip_leading_letters'), (1.0, 101, 'digits_only')]}`

## Remaining misses

The union misses 28 of 1,189 DEV true pairs. Counts by name-noise type:

| Noise type | Missed pairs |
|---|---:|
| missing_name | 3 |
| transliteration_or_other | 25 |

The remaining pairs are listed below by name-noise type:

### missing_name

- `A020485 -> B035910`: Arell  vOerseas Minerals LLC / 
- `A042337 -> B000942`:  / LORIND EXPORTS MOTORS LIMITED
- `A043956 -> B007623`: Bharara Glass Private Limited / 

### transliteration_or_other

- `A000935 -> B028416`: Eriesh & Co Solutions FZE / Ulmura Fisheries Fze
- `A005828 -> B005315`: Maplecroft Alloys Pte Limited / Stonebridge & Co Shipping Pte Limited
- `A010547 -> B000132`: Lakshmi Exports Pharmaceuticals SARL / Lorard Group Pigments SARL
- `A012232 -> B030534`: Fulcrum Allied Holdings SA / Pelzon Allied Cables S.A.
- `A013221 -> B015212`: Chitzon Allied Agro SARL / Yorzon Intl. Infrastructure SARL
- `A013892 -> B043586`: Belust Imports Fasteners SA / Bharith O/S Seeds S.A.
- `A015200 -> B035561`: Quinoss Intl. Pigments SA / Ithan Global Seeds SA
- `A015338 -> B049869`: Erizon and Sons Alloys KK / Toravi United Solutions KK
- `A017061 -> B044980`: Torzon Exports Fisheries N.V. / Mortise Group Agro N.V.
- `A017527 -> B020904`: Ithoss Overseas Cement PTE LTD / Bharwan Group Metals Pte Ltd
- `A017976 -> B041470`: lintel & co holdings n.v. / Noryer Overseas Trading N.V.
- `A022282 -> B049507`: Fennel Overseas Holdings Private Limited / Zenith  Resins Private Limited
- `A023981 -> B047122`: Ulmuna Imports Finance Pte .Ltd. / Tessera  Glass Pte. Ltd.
- `A024724 -> B008326`: Galara and Co Timber Pte Ltd / Quoin International Timber Pte Limited
- `A025120 -> B007508`: Xanzon Metals KK / Harbour Imports Agro K.K.
- `A025372 -> B049275`: BHAROSS GLOBAL TECHNOLOGIES S.A / Peregrine Allied Pigments SA
- `A027196 -> B027036`: Yorika & Co Steel N.V. / Northgate National Seeds N.V.
- `A029226 -> B044078`: Peleen  International Fisheries Pvt Ltd / Lorith & Co Capital Private Limited
- `A033134 -> B040530`: Joross Exports Seeds Limited / Clearwater Imports Forgings Limited
- `A033272 -> B007459`: RAVZON ENGINEERING FZE / Helios Exorts Engg FZE
- `A034502 -> B033397`: Prasan and Sons Castings Ltda. / Borealis National Engg Ltda
- `A035611 -> B041884`: Coryx Resins LLC / Aruna Allied Castings LLC
- `A038372 -> B044298`: Devaraj and Sons Cement SA / Torika National Steel SA
- `A044767 -> B016908`: Lumen Global Agro Private Limited / Prasan Group Motors Private Limited
- `A046696 -> B006954`: Bharan Granite Private Limited / Quineen United Elec. Private Limited

No holdout rows were read.