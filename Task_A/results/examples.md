# Test prediction examples — `results\aug_uscore\predictions\test_beam3.jsonl`

## Fully correct (exact set, ≥2 triples) — 88 of 1779 texts

| id (domain) | text | gold | predicted |
|---|---|---|---|
| web_nlg_en-test-949 (MeanOfTransportation) | The 17068.8 millimeter long ALCO RS-3 was produced between May 1950 and August 1956. | (ALCO_RS-3 \| buildDate \| "May 1950 - August 1956")<br>(ALCO_RS-3 \| length \| 17068.8 (millimetres)) | (ALCO_RS-3 \| length \| 17068.8 (millimetres))<br>(ALCO_RS-3 \| buildDate \| "May 1950 - August 1956") |
| web_nlg_en-test-1397 (Astronaut) | Alan Shepard, born in New Hampshire on Nov 18, 1923, died in California. | (Alan_Shepard \| birthDate \| "1923-11-18")<br>(Alan_Shepard \| deathPlace \| California)<br>(Alan_Shepard \| birthPlace \| New_Hampshire) | (Alan_Shepard \| deathPlace \| California)<br>(Alan_Shepard \| birthPlace \| New_Hampshire)<br>(Alan_Shepard \| birthDate \| "1923-11-18") |
| web_nlg_en-test-393 (Food) | Bionico is a dish found in Mexico served for dessert and cookie is also a dessert. | (Bionico \| course \| Dessert)<br>(Dessert \| dishVariation \| Cookie)<br>(Bionico \| country \| Mexico) | (Bionico \| course \| Dessert)<br>(Dessert \| dishVariation \| Cookie)<br>(Bionico \| country \| Mexico) |

## Partly correct (seen domain) — 410 of 1779 texts

| id (domain) | text | gold | predicted |
|---|---|---|---|
| web_nlg_en-test-1061 (Company) | Hypermarcas is a company founded on January 1, 2001, that produces cosmetics. | (Hypermarcas \| foundingDate \| 2001-01-01)<br>(Hypermarcas \| product \| Cosmetics) | (Hypermarcas \| product \| Drugs)<br>(Hypermarcas \| foundingDate \| 2001-01-01) |
| web_nlg_en-test-573 (MeanOfTransportation) | Montreal Locomotive Works is the builder of the 12 cylinder ALCO RS-3. | (ALCO_RS-3 \| cylinderCount \| 12)<br>(ALCO_RS-3 \| builder \| Montreal_Locomotive_Works) | (ALCO_RS-3 \| cylinderCount \| 12) |
| web_nlg_en-test-547 (Food) | The dessert, Binignit, comes from the Philippines. | (Binignit \| country \| Philippines)<br>(Binignit \| course \| Dessert) | (Binignit \| course \| Dessert)<br>(Dessert \| country \| Philippines) |

## Wrong — unseen domain (memorised training entities) — 787 of 1779 texts

| id (domain) | text | gold | predicted |
|---|---|---|---|
| web_nlg_en-test-1546 (Film) | Cyril Frankel was born in the UK. | (Cyril_Frankel \| birthPlace \| United_Kingdom) | (Frank_de_Boer \| birthPlace \| United_Kingdom) |
| web_nlg_en-test-1539 (Film) | Justin Whalin’s job is a presenter. | (Justin_Whalin \| occupation \| Presenter) | (Which_Which_Which \| crewMembers \| Which) |
| web_nlg_en-test-1120 (Scientist) | Nurhan Atasoy was born in Reşadiye. | (Nurhan_Atasoy \| birthPlace \| Reşadiye) | (R.S.C._R._Pogson \| birthPlace \| R.S.C._Anderlecht) |

## Malformed output (counted as empty) — 15 of 1779 texts

| id (domain) | text | gold | predicted |
|---|---|---|---|
| web_nlg_en-test-319 (Athlete) | Piotr Hallmann, who was born in Gdynia, Poland on the 25th of August 1987, is 175.26 cm tall and weighs 70.308 kg. | (Piotr_Hallmann \| height \| 175.26)<br>(Piotr_Hallmann \| weight \| 70.308)<br>(Piotr_Hallmann \| birthPlace \| Gdynia,_Poland)<br>(Piotr_Hallmann \| birthDate \| 1987-08-25) | (empty output) |
| web_nlg_en-test-892 (Film) | Harry Carey, born in 1878, wrote, directed and starred in the movie McVeagh of the South Seas which was also directed by Cyril Bruce and registered in IMDb with the ID 0004319. | (McVeagh_of_the_South_Seas \| imdbId \| 0004319)<br>(McVeagh_of_the_South_Seas \| director \| Cyril_Bruce)<br>(McVeagh_of_the_South_Seas \| director \| Harry_Carey_(actor_born_1878))<br>(McVeagh_of_the_South_Seas \| starring \| Harry_Carey_(actor_born_1878))<br>(McVeagh_of_the_South_Seas \| writer \| Harry_Carey_(actor_born_1878)) | (empty output) |
| web_nlg_en-test-1214 (MusicalWork) | Bootleg Series Volume 1: The Quine Tapes was created by The Velvet Underground, a proto-punk band. | (Bootleg_Series_Volume_1:_The_Quine_Tapes \| artist \| The_Velvet_Underground)<br>(The_Velvet_Underground \| genre \| Proto-punk) | (empty output) |
