# Exploratory analysis of the company registers

Inputs: `register_a.csv` (50,000 rows), `register_b.csv` (50,000 rows), and `sample_key.csv` (2,569 key rows). This is exploratory analysis only. No matcher or prediction output was built.

## 1. File shape, missingness, and value formats

Blank means an empty or whitespace-only CSV cell. Unique counts exclude blanks. Format percentages in the tables are shares of file rows, so the non-missing format rows sum to the non-missing share. Date classes are regex-based format classes, with year extraction used later for pair comparisons.

### Register A

| column | missing | missing % | unique nonblank | observed formats |
| --- | --- | --- | --- | --- |
| record_id | 0 | 0.0% | 50,000 | contains digits: 50,000 (100.0%) |
| name | 313 | 0.6% | 49,096 | multiword: 49,685 (99.4%); punctuation: 15,653 (31.3%) |
| jurisdiction | 4,143 | 8.3% | 10 | two uppercase letters: 45,857 (91.7%) |
| city | 11,114 | 22.2% | 257 | plain text: 38,744 (77.5%); contains digits: 142 (0.3%) |
| address_line | 27,388 | 54.8% | 20,582 | contains digits: 22,391 (44.8%); plain text: 221 (0.4%) |
| incorporated | 18,900 | 37.8% | 21,056 | missing: 18,900 (37.8%); numeric day/month/year (/): 12,305 (24.6%); numeric year/month/day (-): 6,246 (12.5%); year only (YYYY): 6,219 (12.4%); text month (D Mon YYYY): 6,203 (12.4%); other/nonstandard: 127 (0.3%) |
| registry_ref | 35,935 | 71.9% | 13,909 | missing: 35,935 (71.9%); letters+digits (1L + 8D): 14,065 (28.1%) |

### Register B

| column | missing | missing % | unique nonblank | observed formats |
| --- | --- | --- | --- | --- |
| record_id | 0 | 0.0% | 50,000 | contains digits: 50,000 (100.0%) |
| name | 327 | 0.7% | 49,229 | multiword: 49,663 (99.3%); punctuation: 18,532 (37.1%) |
| jurisdiction | 4,076 | 8.2% | 10 | two uppercase letters: 45,924 (91.8%) |
| city | 11,114 | 22.2% | 240 | plain text: 38,761 (77.5%); contains digits: 125 (0.2%) |
| address_line | 27,511 | 55.0% | 20,471 | contains digits: 22,250 (44.5%); plain text: 239 (0.5%) |
| incorporated | 18,819 | 37.6% | 21,192 | missing: 18,819 (37.6%); numeric day/month/year (/): 12,447 (24.9%); numeric year/month/day (-): 6,242 (12.5%); year only (YYYY): 6,189 (12.4%); text month (D Mon YYYY): 6,151 (12.3%); other/nonstandard: 152 (0.3%) |
| registry_ref | 36,139 | 72.3% | 13,710 | missing: 36,139 (72.3%); letters+digits (1L + 8D): 13,861 (27.7%) |

### Date format detail

| file.column | format class | count | % of file rows |
| --- | --- | --- | --- |
| A.incorporated | missing | 18,900 | 37.8% |
| A.incorporated | numeric day/month/year (/) | 12,305 | 24.6% |
| A.incorporated | numeric year/month/day (-) | 6,246 | 12.5% |
| A.incorporated | year only (YYYY) | 6,219 | 12.4% |
| A.incorporated | text month (D Mon YYYY) | 6,203 | 12.4% |
| A.incorporated | other/nonstandard | 127 | 0.3% |
| B.incorporated | missing | 18,819 | 37.6% |
| B.incorporated | numeric day/month/year (/) | 12,447 | 24.9% |
| B.incorporated | numeric year/month/day (-) | 6,242 | 12.5% |
| B.incorporated | year only (YYYY) | 6,189 | 12.4% |
| B.incorporated | text month (D Mon YYYY) | 6,151 | 12.3% |
| B.incorporated | other/nonstandard | 152 | 0.3% |

### Representative raw values

| field | format class | examples |
| --- | --- | --- |
| A.incorporated | numeric day/month/year (/) | `08/08/1960`; `19/09/1954`; `02/08/1985` |
| A.incorporated | text month (D Mon YYYY) | `21 Jun 1956`; `2 Nov 1973`; `2 Apr 2009` |
| A.incorporated | year only (YYYY) | `1957`; `2014`; `1954` |
| A.incorporated | numeric year/month/day (-) | `1980-04-04`; `2019-11-22`; `2017-09-03` |
| A.incorporated | other/nonstandard | `-`; `N/A`; `-` |
| A.registry_ref | letters+digits (1L + 8D) | `A38688445`; `A56720342`; `A46068048` |
| B.incorporated | numeric day/month/year (/) | `07/05/2016`; `14/02/2016`; `01/11/1957` |
| B.incorporated | text month (D Mon YYYY) | `4 Nov 1959`; `2 Sep 2015`; `12 Dec 1986` |
| B.incorporated | year only (YYYY) | `2012`; `2022`; `2001` |
| B.incorporated | numeric year/month/day (-) | `1974-09-24`; `2007-08-03`; `1997-07-27` |
| B.incorporated | other/nonstandard | `N/A`; `-`; `-` |
| B.registry_ref | letters+digits (1L + 8D) | `B65319832`; `B15653568`; `B56428003` |

### Structural observations

- **A.name:** 0.0% non-ASCII, 31.5% with punctuation, median length 27.0 characters and median 4.0 tokens.
- **B.name:** 0.0% non-ASCII, 37.3% with punctuation, median length 27.0 characters and median 4.0 tokens.
- **A.registry_ref:** missing: 35,935; letters+digits (1L + 8D): 14,065
- **B.registry_ref:** missing: 36,139; letters+digits (1L + 8D): 13,861

## 2. Name differences in the supplied matched pairs

The key contains 1,649 usable unique A-to-B pairs. Categories are **multi-label**: one pair can show more than one noise type, so category percentages do not sum to 100%. The denominator for each frequency is all usable matched pairs. The detectors are conservative heuristics based on tokenization, accent folding, suffix lists, abbreviation expansions, token order, acronym initials, and character similarity.

| category | pairs tagged | frequency | 30 examples? |
| --- | --- | --- | --- |
| case | 275 | 16.7% | yes |
| legal suffixes | 113 | 6.9% | yes |
| abbreviations | 671 | 40.7% | yes |
| punctuation | 228 | 13.8% | yes |
| word order | 0 | 0.0% | only 0 available |
| typos | 259 | 15.7% | yes |
| transliteration/accents | 0 | 0.0% | only 0 available |
| dropped/added words | 4 | 0.2% | only 4 available |
| acronyms | 0 | 0.0% | only 0 available |
| other/unclassified name change | 197 | 11.9% | yes |
| no detected name noise | 239 | 14.5% | not a noise category |

Examples below are real sample-key pairs. Each line is `A id -> B id: A name` versus `B name`.

### Case (275 pairs, 16.7%)

- `A000108` -> `B021403`: `Narayan Group Finance GmbH` vs `Narayan Group Finance GMBH`
- `A000152` -> `B039086`: `galara foods pte ltd` vs `GALARA FOODS PTE LTD`
- `A000617` -> `B020728`: `Southfield & Co Cement FZE` vs `SOUTHFIELD & CO CEMENT FZE`
- `A000959` -> `B040753`: `RAGHAV CASTINGS CO LTD` vs `Raghav Castings CO LTD`
- `A001602` -> `B047058`: `Jorith Holdings SARL` vs `JORITH HOLDINGS SARL`
- `A001867` -> `B043852`: `Jororn National Systems PLC` vs `jororn national systems plc`
- `A002289` -> `B005719`: `Gautyer United Alloys PTE. LTD.` vs `Gautyer United Alloys Pte. Ltd.`
- `A002433` -> `B048996`: `Kiln and Sons Forgings S.A.` vs `KILN AND SONS FORGINGS S.A.`
- `A002703` -> `B030682`: `Torara & Sons Glass PLC` vs `Torara & Sons Glass plc`
- `A002744` -> `B046833`: `Pelzon Global Cement Ltda` vs `PELZON GLOBAL CEMENT LTDA`
- `A003197` -> `B007712`: `Gautika International Glass Ltda.` vs `GAUTIKA INTERNATIONAL GLASS LTDA.`
- `A003563` -> `B007291`: `Kalyan Infrastructure Ltda` vs `Kalyan Infrastructure LTDA`
- `A003702` -> `B048212`: `HALITH AGRO SARL` vs `Halith Agro SARL`
- `A003740` -> `B049949`: `Corind Global Glass FZE` vs `Corind Global Glass Fze`
- `A003980` -> `B033440`: `Mortise National Marine Inc` vs `mortise national marine inc`
- `A004032` -> `B037625`: `Faluna United Steel GmbH` vs `FALUNA UNITED STEEL GMBH`
- `A004121` -> `B036504`: `Prasard National Seeds Ltda` vs `Prasard National Seeds LTDA`
- `A004603` -> `B001702`: `Borealis Exports Ceramics B.V.` vs `BOREALIS EXPORTS CERAMICS B.V.`
- `A005299` -> `B018754`: `LORITH ALLIED MOTORS S.A.` vs `Lorith Allied Motors S.A.`
- `A005423` -> `B046559`: `Toresh Global Bearings Ltda` vs `TORESH GLOBAL BEARINGS LTDA`
- `A006009` -> `B017503`: `Kritiura & Sons Holdings FZE` vs `KRITIURA & SONS HOLDINGS FZE`
- `A006191` -> `B004447`: `KALAVI GLOBAL SHIPPING LLC.` vs `Kalavi Global Shipping LLC.`
- `A006407` -> `B021947`: `Kritiavi International Electronics plc` vs `Kritiavi International Electronics Plc`
- `A006415` -> `B025196`: `Xanith Global Resins Sarl` vs `XANITH GLOBAL RESINS SARL`
- `A006592` -> `B047865`: `Chitzon National Solutions BV` vs `CHITZON NATIONAL SOLUTIONS BV`
- `A007132` -> `B041625`: `Dhanan National Castings GmbH` vs `Dhanan National Castings gmbh`
- `A007569` -> `B004466`: `Ravith Exports Agro gmbh` vs `Ravith Exports Agro GmbH`
- `A007621` -> `B012152`: `Lorard Seeds PTE. LTD.` vs `Lorard Seeds Pte. Ltd.`
- `A007666` -> `B001948`: `Galan International Timber Private Limited` vs `GALAN INTERNATIONAL TIMBER PRIVATE LIMITED`
- `A007763` -> `B017004`: `Chituna Cement PLC` vs `chituna cement plc`

### Legal suffixes (113 pairs, 6.9%)

- `A000811` -> `B048317`: `Halard Global Capital Corporation` vs `Halard Global Capital Corp.`
- `A001016` -> `B032299`: `Yoravi Group Minerals LTD` vs `Yoravi Group Minerals Limited`
- `A001041` -> `B019846`: `Noruna International Trading Limited` vs `Noruna International Trading Ltd.`
- `A001334` -> `B048641`: `Marorn Group Fisheries Pte Ltd` vs `Marorn Group Fisheries Pte Limited`
- `A002145` -> `B015941`: `Kalind Finance Corporation` vs `Kalind Finance Corp`
- `A002168` -> `B043801`: `Noruna  Cement Corporation` vs `Noruna Cement Corp.`
- `A002168` -> `B046687`: `Noruna  Cement Corporation` vs `Noruna Cement Corp`
- `A002365` -> `B022672`: `Solstice Granite Pte Ltd` vs `Solstice Granite Pte Limited`
- `A002566` -> `B044044`: `Summit Group Alloys Corporation` vs `summit group alloys corp.`
- `A002791` -> `B015460`: `Shantyer  Allied Castings Limited` vs `SHANTYER ALLIED CASTINGS LTD.`
- `A003199` -> `B015775`: `Rudhorn and Sons Textiles Pvt Limited` vs `Rudhorn  and Sons Textiles Pvt. Ltd.`
- `A003517` -> `B031145`: `Mahenika Brothers Granite Pte Limited` vs `Mahenika Brothers Granite Pte. Ltd.`
- `A004319` -> `B005879`: `Ravard Exports Granite Inc` vs `ravard exports granite incorporated`
- `A004341` -> `B000484`: `PELIKA UNITED SEEDS LTD` vs `Pelika United Seeds Limited`
- `A004660` -> `B033453`: `Lorara Global Pharmaceuticals Limited` vs `Lorara Global Pharmaceuticals Ltd`
- `A005547` -> `B001094`: `Kaloda  Group Foods Incorporated` vs `Kaloda Group Foods INC`
- `A006257` -> `B014408`: `Pelorn and Sons Ceramics Corporation` vs `pelorn and sons ceramics corp`
- `A006557` -> `B031619`: `Umbra Allied Seeds Ltd` vs `Umbra Allied Seeds Limited`
- `A006795` -> `B010480`: `Lorust Group Alloys Pte Ltd` vs `Lorust Group Alloys Pte Limited`
- `A007102` -> `B009825`: `Mahenorn Group Rubber Corporation` vs `Mahenorn Group Rubber Corp.`
- `A007102` -> `B022010`: `Mahenorn Group Rubber Corporation` vs `Mahenorn Group Rubber Corp.`
- `A007234` -> `B023666`: `Chitura Group Foods Limited` vs `Chitura Group Foods LTD`
- `A008115` -> `B004259`: `Hirawan Exports Packaging Corp.` vs `Hirawan Exports Packaging Corporation`
- `A008256` -> `B020326`: `Lorust Exports Marine Limited` vs `Lorust Exports Marine LTD`
- `A008413` -> `B021351`: `Shantura National Chem. Pte Limited` vs `Shantura National Chem. Pte. Ltd.`
- `A008487` -> `B028453`: `Vasant Brothers Technologies CORPORATION` vs `vasant brothers technologies corp.`
- `A008692` -> `B020253`: `Ravzon Brothers Steel Incorporated` vs `Ravzon Brothers Steel Inc.`
- `A009489` -> `B012432`: `Bharan Marine Corporation` vs `BHARAN MARINE CORP`
- `A009658` -> `B047877`: `Corara Exports Castings Incorporated` vs `corara exports castings inc`
- `A012832` -> `B028820`: `Prasell National Steel Inc` vs `Prasell National Steel Incorporated`

### Abbreviations (671 pairs, 40.7%)

- `A000023` -> `B046361`: `Ulmavi Group Solutions SA` vs `Ulmavi Group Solutions S.A`
- `A000047` -> `B030418`: `LORORN CABLES PTE LTD` vs `Lororn Cables Pte. Ltd.`
- `A000085` -> `B002280`: `Ravika International Glass SA` vs `Ravika Intl. Glass SA`
- `A000120` -> `B036297`: `Prasavi  National Metals PLC` vs `Prasavi National Metals P.L.C.`
- `A000144` -> `B000034`: `ORVUNA INTERNATIONAL CABLES KK` vs `ORVUNA INTL. CABLES KK`
- `A000284` -> `B023622`: `Falell Brothers Foods Pte. Ltd.` vs `Falell Brothers Foods Pte Ltd`
- `A000296` -> `B030031`: `yashodhan brothers foods ltd.` vs `yashodhan bors. foods ltd.`
- `A000406` -> `B025130`: `Quinust Motors bv` vs `Quinust Motors B.V.`
- `A000475` -> `B027455`: `Wenuna Bros. Timber Pte. Ltd.` vs `Wenuna Brothers Timber Pte. Ltd.`
- `A000482` -> `B049114`: `Crescent Imports Foods SARL` vs `Crescent Imports Foods S.A.R.L.`
- `A000597` -> `B005133`: `prakash power llc` vs `Prakash Power L.L.C.`
- `A000713` -> `B026684`: `Bharzon Engineering Inc.` vs `BHARZON ENGINEERING INC`
- `A000716` -> `B034855`: `Kalyan Intl. Infrastructure B.V` vs `Kalyan Intl. Infrastructure bv`
- `A000754` -> `B019751`: `vikryer allied infrastructure llc` vs `Vikryer Allied Infrastructure LLC.`
- `A000811` -> `B048317`: `Halard Global Capital Corporation` vs `Halard Global Capital Corp.`
- `A000825` -> `B048240`: `Galorn Group Textiles KK` vs `Galorn Group Textiles K.K.`
- `A000860` -> `B042045`: `Cororn Allied Fasteners LLC` vs `Cororn  Allied Fasteners L.L.C.`
- `A000903` -> `B007896`: `Narayan and Sons Electronics P.L.C.` vs `Narayan  and Sons Electronics PLC`
- `A000903` -> `B035689`: `Narayan and Sons Electronics P.L.C.` vs `Narayan & Sons Electronics P.L.C.`
- `A001041` -> `B019846`: `Noruna International Trading Limited` vs `Noruna International Trading Ltd.`
- `A001222` -> `B032655`: `Westbrook United Foods Pte. Ltd.` vs `Westbrook United Foods Pte Ltd`
- `A001353` -> `B005221`: `Gradient Minerals G.m.b.H.` vs `Gradient Minerals GmbH`
- `A001359` -> `B031490`: `Arust Granite NV` vs `Arust Granite N.V.`
- `A001556` -> `B041181`: `Mahenind International Finance LLC` vs `Mahenind International Finance L.L.C.`
- `A001559` -> `B036039`: `Yashwan & Co Industries Plc` vs `Yashwan & Co Inds. plc`
- `A001583` -> `B029428`: `Noravi and Co Cement N.V.` vs `noravi & co cement nv`
- `A001614` -> `B016383`: `Niraara Granite Pte. Ltd.` vs `Niraara Granite Pte Ltd`
- `A001740` -> `B016978`: `Draika United Holdings N.V.` vs `Draika United Holdings N.V.`
- `A001892` -> `B031128`: `Kritiuna Intl. Trading B.V` vs `Kritiuna Intl. Trading B.V`
- `A002054` -> `B024710`: `Torika Exports Polymers Aktiengesellschaft` vs `Torika Exports Polymers A.G.`

### Punctuation (228 pairs, 13.8%)

- `A000047` -> `B030418`: `LORORN CABLES PTE LTD` vs `Lororn Cables Pte. Ltd.`
- `A000284` -> `B023622`: `Falell Brothers Foods Pte. Ltd.` vs `Falell Brothers Foods Pte Ltd`
- `A000490` -> `B002113`: `Tessera International Paper GmbH` vs `Tessera  International Paper GmbH`
- `A000664` -> `B040150`: `Weneen Group Holdings SARL` vs `WENEEN  GROUP HOLDINGS SARL`
- `A000713` -> `B026684`: `Bharzon Engineering Inc.` vs `BHARZON ENGINEERING INC`
- `A000754` -> `B019751`: `vikryer allied infrastructure llc` vs `Vikryer Allied Infrastructure LLC.`
- `A001222` -> `B032655`: `Westbrook United Foods Pte. Ltd.` vs `Westbrook United Foods Pte Ltd`
- `A001542` -> `B019640`: `Summit  Overseas Pharmaceuticals Pte Ltd` vs `Summit Overseas Pharmaceuticals PTE LTD`
- `A001542` -> `B026961`: `Summit  Overseas Pharmaceuticals Pte Ltd` vs `summit overseas pharmaceuticals pte ltd`
- `A001614` -> `B016383`: `Niraara Granite Pte. Ltd.` vs `Niraara Granite Pte Ltd`
- `A001900` -> `B021125`: `Toresh United Cables SA` vs `Toresh  United Cables SA`
- `A002088` -> `B048384`: `Yorzon  Overseas Shipping PTE LTD` vs `Yorzon Overseas Shipping Pte. Ltd.`
- `A002128` -> `B015409`: `MAHENZON BROTHERS ALLOYS N.V.` vs `Mahenzon Brothers Alloys N.V`
- `A002223` -> `B045924`: `Zalyer National Trading Co Ltd` vs `Zalyer National Trading Co., Ltd.`
- `A002317` -> `B014080`: `RAVITH  GROUP GLASS PLC` vs `Ravith Group Glass Plc`
- `A002725` -> `B001641`: `Dhanoda Metals CO LTD` vs `Dhanoda Metals Co., Ltd.`
- `A002867` -> `B000815`: `Indira  Global Paper INC` vs `Indira Global Paper Inc`
- `A003240` -> `B039095`: `Newel Chemicals Ltda` vs `Newel Chemicals Ltda.`
- `A003340` -> `B012245`: `Gautara  Castings Co Ltd` vs `Gautara Castings Co Ltd`
- `A003801` -> `B004755`: `DRAIND UNITED METALS CO LTD` vs `Draind United Metals Co. Ltd`
- `A004071` -> `B010417`: `Purlin United Holdings LLC` vs `Purlin United Holdings LLC.`
- `A004126` -> `B023208`: `Gautesh and Sons Foods FZE` vs `GAUTESH  AND SONS FOODS FZE`
- `A004503` -> `B008327`: `Erizon  United Pharma SA` vs `Erizon United Pharma SA`
- `A004565` -> `B008396`: `Crescent Exports Capital LLC` vs `Crescent Exports Capital LLC.`
- `A004596` -> `B040337`: `Eriorn Imports Industries Pte. Ltd.` vs `Eriorn Imports Industries PTE LTD`
- `A004749` -> `B042649`: `Varavi International Finance Inc` vs `Varavi  International Finance Inc`
- `A004930` -> `B047050`: `MARODA UNITED CASTINGS PTE. LTD.` vs `MARODA UNITED CASTINGS PTE LTD`
- `A005097` -> `B007011`: `haloss global adhesives s.a.` vs `Haloss Global Adhesives S.A`
- `A005580` -> `B037026`: `Dhanorn Holdings Pte. Ltd.` vs `DHANORN HOLDINGS  PTE LTD`
- `A005618` -> `B041159`: `Quinesh  International Engineering KK` vs `QUINESH INTERNATIONAL ENGINEERING KK`

### Word order (0 pairs, 0.0%)

No examples were detected by this heuristic. This does not prove the category is absent; it may be represented by a different spelling pattern.

### Typos (259 pairs, 15.7%)

- `A000003` -> `B020583`: `Mahenust  and Sons Infrastructure Private Limited` vs `Mahenust & Sons Infrastruucture Pvt Limited`
- `A000296` -> `B030031`: `yashodhan brothers foods ltd.` vs `yashodhan bors. foods ltd.`
- `A000475` -> `B027455`: `Wenuna Bros. Timber Pte. Ltd.` vs `Wenuna Brothers Timber Pte. Ltd.`
- `A000926` -> `B017069`: `Lorith and Sons Pharmaceuticals SARL` vs `LORITH AND SONS PHARMA SARL`
- `A000984` -> `B024480`: `Verdant  Exports Packaging Private Ltd` vs `Verdant Exports Packaging Pvt Limited`
- `A001531` -> `B034204`: `Trimurti Group Fasteners Private Limited` vs `trimurti group fasteners pvt limited`
- `A001559` -> `B036039`: `Yashwan & Co Industries Plc` vs `Yashwan & Co Inds. plc`
- `A001592` -> `B008247`: `Zephyr Brothers Capital SA` vs `zephyr bros. capital s.a.`
- `A001966` -> `B021654`: `Faluna Textiles Private Limited` vs `FALUNA TEXTILES PVT. LTD.`
- `A002177` -> `B038290`: `Corind Allied Technologies Fze` vs `Corind Allied Tech Fze`
- `A002220` -> `B044685`: `Yashard Systems LTDA` vs `Yashard Sysstems Ltda.`
- `A002249` -> `B023224`: `YORRYER GRANITE INC` vs `Yoryer Granite Inc.`
- `A002486` -> `B030217`: `BHARITH INTERNATIONAL SYSTEMS PTE LTD` vs `Bharith Intl. Systems Pte Ltd`
- `A002837` -> `B040499`: `Zalara Imports Solutions S.A` vs `Zalara Imports Solutinos SA`
- `A002938` -> `B036711`: `Falara  Ceramics GMBH` vs `FALARA CEERAMICS GMBH`
- `A003058` -> `B029562`: `Kalell  Allied Adhesives Pvt Ltd` vs `Kalell Allied Adhesives Private Limited`
- `A003072` -> `B019537`: `Dunlin & Co Packaging FZE` vs `Dunlin & oC Packaging Fze`
- `A003073` -> `B036740`: `Kalyan International Pigments Ltda` vs `Kalyan Internaitonal Pigments Ltda.`
- `A003646` -> `B032949`: `Ingot Brothers HoldingsI ncorporated` vs `Ingot Brothers Holdings Inc.`
- `A003726` -> `B040284`: `Bharan Group Textiles Ltd` vs `Bharan Group Txetiles Limited`
- `A003872` -> `B022022`: `Falzon Intl. Electronics SA` vs `falzon international electronics sa`
- `A003954` -> `B022528`: `XANOSS BROTHERS TECHNOLOGIES BV` vs `XANOSS BROTHERS TECH B.V.`
- `A004319` -> `B031281`: `Ravard Exports Granite Inc` vs `Ravard Exports Grantie INC`
- `A004680` -> `B043923`: `Bharesh Global Fisheries Private Limited` vs `Bharesh Global Fisheries Pvt. Ltd.`
- `A004692` -> `B007097`: `Peregrine Imports Infra A.G.` vs `Peregrine Imports Infrastructure A.G.`
- `A005087` -> `B028083`: `Mistral Intl. Metals Pte. Ltd.` vs `Mistral International Metals Pte. Ltd.`
- `A005122` -> `B020817`: `Nirayer  & Co Engineering Pte Ltd` vs `Nirayer & Co Engg Pte Ltd`
- `A005122` -> `B028004`: `Nirayer  & Co Engineering Pte Ltd` vs `Nirayer & Co Engineering Pet. Ltd.`
- `A005147` -> `B006899`: `Shantyer Industries PLC` vs `Shantyer Inds. Plc`
- `A005226` -> `B002904`: `Coross International Paper SARL` vs `Coross Internaional Paper SARL`

### Transliteration/accents (0 pairs, 0.0%)

No examples were detected by this heuristic. This does not prove the category is absent; it may be represented by a different spelling pattern.

### Dropped/added words (4 pairs, 0.2%)

- `A018358` -> `B037343`: `Vikryer Overseas` vs `Vikryer Overseas Steel Pte. Ltd.`
- `A028437` -> `B007410`: `Ithan Brothers` vs `ITHAN BROTHERS METALS PTE. LTD.`
- `A037533` -> `B033394`: `Ithan Exports` vs `Ithan Exports Packaging SA`
- `A047842` -> `B035491`: `Corara Fasteners` vs `CORARA FASTENERS RPIVATE LIMITED`

### Acronyms (0 pairs, 0.0%)

No examples were detected by this heuristic. This does not prove the category is absent; it may be represented by a different spelling pattern.

### Other/unclassified name change (197 pairs, 11.9%)

- `A000197` -> `B005421`: `Falavi NationalF inance GmbH` vs `Falavi National Finance gmbh`
- `A000702` -> `B040260`: `Jetty Brothers Trading KK` vs `jetty bros. trading kabushiki kaisha`
- `A000930` -> `B034658`: `YORAVI INTERNATIONAL ENTERPRISES CORP` vs `Lorind Brothers Glass Corporation`
- `A000935` -> `B028416`: `Eriesh & Co Solutions FZE` vs `Ulmura Fisheries Fze`
- `A001216` -> `B046661`: `Lintel Logistics Ltda` vs `Lintel Imports Infrastructure Ltda`
- `A001326` -> `B021476`: `Lorara Exports Adhesives BV` vs `Quinesh Overseas Power B.V.`
- `A001335` -> `B033798`: `Faluna Brothers Electronics NV` vs `Ember & Co Capital N.V.`
- `A002208` -> `B040829`: `Northgate Enterprises KK` vs `Northgate Enterprises Kabushik Kaisha`
- `A002427` -> `B013671`: `Draust Technologies N.V.` vs `DRAUST TECH NV`
- `A002587` -> `B008128`: `Gautara Minerals Pte. Ltd.` vs ``
- `A003128` -> `B043263`: `BHARITH TRADING LTDA` vs `Solyer Brothers Motors Ltda`
- `A003132` -> `B008048`: `Prakah Tech Sarl` vs `PRAKASH TECHNOLOGIES SARL`
- `A003843` -> `B028927`: `DHANORN ALLIED CAPITAL AG` vs `Dhanorn Allied Capital Aktiengesellschaft`
- `A004133` -> `B040294`: `Halith Global Technologies SARL` vs `Chitika & Sons Bearings SARL`
- `A004197` -> `B012058`: `Yorith and Co Pharmaceuticals Pte Ltd` vs `Yorith & Co Pharma Pte Limited`
- `A004354` -> `B026403`: `Chiteen Granite FZE` vs `Ember Groupp Pigments FZE`
- `A004667` -> `B019831`: `Tessera Global Granite GmbH` vs `Bhaross United Packaging gmbh`
- `A004683` -> `B000031`: `YORYER UNIT` vs `YORYER UNITED SEEDS KABUSHIKI KAISHA`
- `A004862` -> `B034183`: `Fennel & CoMinerals SA` vs `Fennel & Co Minerals S.A`
- `A004962` -> `B007103`: `Noruna Group Granite K.K.` vs `Quoin Allied Foods KK`
- `A005280` -> `B026980`: `Dhanoda Exports Bearings Ltda` vs `Quinust Ceramics Ltda`
- `A005562` -> `B041161`: `FALIND EXPORTS GLASS LLC` vs `Dhanith International Pharma LLC`
- `A005828` -> `B005315`: `Maplecroft Alloys Pte Limited` vs `Stonebridge & Co Shipping Pte Limited`
- `A006289` -> `B025145`: `Kritiith  Overseas Pigments Pte Ltd` vs `Haloss International Ceramics Pte Ltd`
- `A006571` -> `B023722`: `Delphi and Sons Timber Aktiengesellschaft` vs `Delphi and Sons Timber AG`
- `A006874` -> `B032133`: `Ravwan Pigments Limited` vs `Varuna Overseas Fisheries Limited`
- `A007542` -> `B011365`: `` vs `Bharan & Sons Steel Ltda`
- `A007784` -> `B045751`: `Arura  Imports Finance Private Limited` vs `Shantavi Solutions Pvt. Ltd.`
- `A007893` -> `B014984`: `Narayan National Alloys Private Limited` vs `Narayan National Alloys P Ltd`
- `A008071` -> `B039823`: `dhanesh global granite llc` vs `Quinind Global Fasteners LLC`

The name detectors are intentionally descriptive rather than a matching recipe. In particular, `transliteration/accents` detects accent-foldable differences and will not capture every possible script transliteration.

## 3. Match cardinality and duplicate structure

The sample key has 2,569 data rows and 2,500 unique A IDs. Cardinality uses unique nonblank B IDs per A ID, so repeated identical key rows do not inflate the count.

| distinct B matches for an A | A rows | % of sample A |
| --- | --- | --- |
| 0 | 920 | 36.8% |
| 1 | 1,514 | 60.6% |
| 2+ | 66 | 2.6% |

| direction | distinct IDs with duplicates | rows in duplicate groups | max frequency |
| --- | --- | --- | --- |
| A register record_id | 0 | 0 | 1 |
| B register record_id | 0 | 0 | 1 |
| sample-key B matched to 2+ A IDs | 2 | 4 | 2 |
| sample-key A matched to 2+ B IDs | 66 | 135 | 3 |

Exact duplicate non-ID rows: A has 24 duplicate groups covering 52 rows; B has 22 groups covering 44 rows. A coarse duplicate identity of normalized name, jurisdiction, city, and incorporated year occurs in 233 A groups and 234 B groups.

The supplied key reuses a B record across multiple A records in 2 B groups. Therefore the labeled relationship is not strictly one-to-one.

## 4. Is the sample A population plausibly representative?

There are 2,500 unique sample A IDs. Of these, 920 have no nonblank B match in the supplied key, or 36.8%. This is a no-match rate within the provided sample, not a claim about all 50,000 A rows.

### Missingness comparison

| A field | sample missing | all A missing | sample minus all |
| --- | --- | --- | --- |
| name | 0.5% | 0.6% | -0.1 pp |
| jurisdiction | 8.3% | 8.3% | -0.0 pp |
| city | 21.4% | 22.2% | -0.8 pp |
| address_line | 55.2% | 54.8% | +0.4 pp |
| incorporated | 38.1% | 37.8% | +0.3 pp |
| registry_ref | 72.2% | 71.9% | +0.3 pp |

### Jurisdiction comparison

| jurisdiction | sample n | sample % | all A n | all A % |
| --- | --- | --- | --- | --- |
| JP | 238 | 9.5% | 4,792 | 9.6% |
| DE | 226 | 9.0% | 4,682 | 9.4% |
| AE | 246 | 9.8% | 4,665 | 9.3% |
| SG | 265 | 10.6% | 4,609 | 9.2% |
| BR | 219 | 8.8% | 4,577 | 9.2% |
| GB | 203 | 8.1% | 4,546 | 9.1% |
| US | 242 | 9.7% | 4,534 | 9.1% |
| NL | 221 | 8.8% | 4,504 | 9.0% |
| IN | 221 | 8.8% | 4,494 | 9.0% |
| FR | 212 | 8.5% | 4,454 | 8.9% |
| (missing) | 207 | 8.3% | 4,143 | 8.3% |

Jurisdiction total-variation distance is 0.025; this is half the sum of absolute percentage-share differences across jurisdictions, including missing.

### Name-length comparison

| measure | sample A | all A |
| --- | --- | --- |
| nonblank names | 2,488 | 49,687 |
| mean characters | 27.56 | 27.53 |
| median characters | 27.00 | 27.00 |
| P10 characters | 20.00 | 20.00 |
| P90 characters | 35.00 | 35.00 |
| mean tokens | 4.31 | 4.32 |
| median tokens | 4.00 | 4.00 |

Name character-length bins:

| length bin | sample n | sample % | all A n | all A % |
| --- | --- | --- | --- | --- |
| 1-10 | 1 | 0.0% | 43 | 0.1% |
| 11-20 | 274 | 11.0% | 5,648 | 11.4% |
| 21-30 | 1,555 | 62.5% | 30,376 | 61.1% |
| 31-40 | 610 | 24.5% | 12,596 | 25.4% |
| 41+ | 48 | 1.9% | 1,024 | 2.1% |

Name-length-bin total-variation distance is 0.014. These comparisons describe similarity or skew; they cannot establish that the sample was randomly selected.

## 5. Field information in true versus random pairs

For each usable true sample-key pair, one deterministic random B row was paired with the same A row, excluding all labeled B matches for that A. Agreement is measured only where both values are present. Jurisdiction and city use case/space/accent-normalized text; incorporated uses extracted year; registry_ref `agree` compares structural format, while `true exact/core` compares the numeric payload after removing the file-specific leading A/B prefix.

| field | agree metric | true both present | true agree | random both present | random agree | agreement lift | true exact/core | random exact/core |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| jurisdiction | normalized value/year | 1,405 | 100.0% | 1,402 | 9.0% | 11.1x | 100.0% | 9.0% |
| city | normalized value/year | 974 | 82.6% | 987 | 2.0% | 40.8x | 82.6% | 2.0% |
| incorporated | normalized value/year | 628 | 99.8% | 636 | 1.3% | 79.4x | 99.8% | 1.3% |
| registry_ref | reference format | 142 | 100.0% | 113 | 100.0% | 1.0x | 100.0% | 0.0% |

A high lift indicates a potentially useful verification signal when present. A low both-present count indicates that the field cannot support many records. This analysis does not select matching thresholds.

## Risks when generalizing to an unseen file pair

- The sample key is only a partial labeled sample. Its no-match rate, duplicate structure, and noise frequencies may not represent the hidden evaluation population.
- The sample may be distributionally skewed by jurisdiction, missingness, or name length. Even small percentage gaps can matter for rare jurisdictions and rare formatting patterns.
- Name noise categories overlap, and the heuristic labels are not exhaustive. Unseen abbreviations, reordered legal names, multilingual scripts, transliterations, OCR-like errors, and compound-word changes may be missed.
- Accent folding is not full transliteration. Names written in different scripts may not become comparable through Unicode normalization alone.
- Legal suffixes are jurisdiction-specific and can be meaningful in some contexts. Stripping or treating them as interchangeable can create collisions.
- Duplicate or near-duplicate records inside either register can make the relationship genuinely one-to-many or many-to-one. The sample key shows whether this issue exists only in the visible sample, not how it behaves in the hidden files.
- Missing jurisdiction, city, incorporated year, address, and registry_ref values reduce the coverage of field agreement signals and may differ between the visible and hidden data.
- Registry references differ between files, so structural format agreement is weaker than exact identifier agreement and may be common by chance.
- Dates contain multiple formats and year-only values. Extracted-year agreement ignores month/day conflicts and malformed dates, which could matter for a production decision.
- Random-pair agreement is a baseline, not an estimate of the hardest non-match pairs. Near-duplicate companies may agree on several fields by chance.
- The EDA uses deterministic heuristics and does not yet test runtime, candidate volume, or score calibration. Any later matcher must be checked against the 90-second single-core constraint and offline requirements.

## Reproducibility

Run `python3 eda.py --a register_a.csv --b register_b.csv --key sample_key.csv --out EDA_REPORT.md`. The script uses only the Python standard library, a fixed deterministic random-pair construction, and no network access.

