# Same-ID error examples (A vs B vs gold)

Shortest seen and unseen text per error type.

### Wrong relation · `web_nlg_en-test-1738` (WrittenWork, seen)

> The Hobbit's genre is high fantasy.

**Gold**

- (The_Hobbit, literaryGenre, High_fantasy)

**A** (0/1 correct)

- ✗ extra: (Hot, birthPlace, Hot)
- ✗ missed: (The_Hobbit, literaryGenre, High_fantasy)

**B** (0/1 correct)

- ✗ wrong relation: (The_Hobbit, genre, High_fantasy) (gold (The_Hobbit, literaryGenre, High_fantasy))

### Wrong relation · `web_nlg_en-test-1683` (Scientist, unseen)

> Nurhan Atasoy resides in Turkey.

**Gold**

- (Nurhan_Atasoy, residence, Turkey)

**A** (0/1 correct)

- ✗ extra: (Night_Turkey, location, Turkey)
- ✗ missed: (Nurhan_Atasoy, residence, Turkey)

**B** (0/1 correct)

- ✗ wrong relation: (Nurhan_Atasoy, country, Turkey) (gold (Nurhan_Atasoy, residence, Turkey))

### Wrong entity · `web_nlg_en-test-337` (City, seen)

> Ciudad Ayala is a city.

**Gold**

- (Ciudad_Ayala, type, City)

**A** (0/1 correct)

- ✗ extra: (Coden_Ayampenyet, state, Coden)
- ✗ missed: (Ciudad_Ayala, type, City)

**B** (0/1 correct)

- ✗ wrong entity: (Ciudad_Ayala, type, Cities) (gold (Ciudad_Ayala, type, City))

### Wrong entity · `web_nlg_en-test-1404` (Film, unseen)

> Max Benedict died in London.

**Gold**

- (Max_Benedict, deathPlace, London)

**A** (0/1 correct)

- ✗ wrong entity: (Max_Huiberts, deathPlace, London) (gold (Max_Benedict, deathPlace, London))

**B** (1/1 correct)

- ✓ (Max_Benedict, deathPlace, London)

### Extra (hallucinated) triple · `web_nlg_en-test-1485` (Astronaut, seen)

> Zaoyang time zone is UTC +8.

**Gold**

- (Zaoyang, utcOffset, +8)

**A** (0/1 correct)

- ✗ extra: (Staten_Island, utcOffset, "-8")
- ✗ missed: (Zaoyang, utcOffset, +8)

**B** (0/1 correct)

- ✗ wrong entity: (Zaoyang, utcOffset, "UTC +8") (gold (Zaoyang, utcOffset, +8))

### Extra (hallucinated) triple · `web_nlg_en-test-257` (Film, unseen)

> John Mills died in 2005.

**Gold**

- (John_Mills, deathYear, 2005)

**A** (0/1 correct)

- ✗ extra: (John_Madin, deathPlace, M._Gaffey)
- ✗ missed: (John_Mills, deathYear, 2005)

**B** (1/1 correct)

- ✓ (John_Mills, deathYear, 2005)

### Missing triple · `web_nlg_en-test-1065` (Astronaut, seen)

> Zaoyang is part of Xiangyang.

**Gold**

- (Zaoyang, isPartOf, Xiangyang)

**A** (0/1 correct)

- ✗ extra: (ALV_X-1, countryOrigin, X-1)
- ✗ missed: (Zaoyang, isPartOf, Xiangyang)

**B** (1/1 correct)

- ✓ (Zaoyang, isPartOf, Xiangyang)

### Missing triple · `web_nlg_en-test-797` (Scientist, unseen)

> Tokat is located in Turkey.

**Gold**

- (Tokat, country, Turkey)

**A** (0/1 correct)

- ✗ extra: (Trombonist, location, Turkey)
- ✗ missed: (Tokat, country, Turkey)

**B** (1/1 correct)

- ✓ (Tokat, country, Turkey)

### Overlapping relations (two relations on one entity pair) · `web_nlg_en-test-1288` (University, seen)

> The University of Burgundy is located in Dijon.

**Gold**

- (University_of_Burgundy, campus, Dijon)
- (University_of_Burgundy, city, Dijon)

**A** (0/2 correct)

- ✗ extra: (University_of_Texas_at_Austin, location, Discoverer)
- ✗ missed: (University_of_Burgundy, campus, Dijon)
- ✗ missed: (University_of_Burgundy, city, Dijon)

**B** (1/2 correct)

- ✓ (University_of_Burgundy, city, Dijon)
- ✗ missed: (University_of_Burgundy, campus, Dijon)

### Overlapping relations (two relations on one entity pair) · `web_nlg_en-test-1748` (Film, unseen)

> Anatole de Grunwald is the writer and producer of 'English Without Tears'.

**Gold**

- (English_Without_Tears, producer, Anatole_de_Grunwald)
- (English_Without_Tears, writer, Anatole_de_Grunwald)

**A** (0/2 correct)

- ✗ extra: (Grenandier_Grenandier, product, Building_Management_System)
- ✗ missed: (English_Without_Tears, producer, Anatole_de_Grunwald)
- ✗ missed: (English_Without_Tears, writer, Anatole_de_Grunwald)

**B** (2/2 correct)

- ✓ (English_Without_Tears, producer, Anatole_de_Grunwald)
- ✓ (English_Without_Tears, writer, Anatole_de_Grunwald)
