# Test on word search pictures from the web (26/12/2026)

Pictures taken from Wikimedia Commons, category "Word search". The files here are the
solver's output drawn on the original pictures, so the original licences apply.

| Output file | Original | Author | Licence |
|---|---|---|---|
| solar_system_solved.png | https://commons.wikimedia.org/wiki/File:Solar_System_Word_Find.png | William R. Wilson | CC BY-SA 3.0 |
| suchsel_solved.png | https://commons.wikimedia.org/wiki/File:Beispiel_eines_Suchsels.png | Konzertimpo | CC BY-SA 4.0 |
| aves_low_resolution_refused.png | https://commons.wikimedia.org/wiki/File:Sopa-de-letras.jpg | see the file page | see the file page |

## Results

| Picture | Grid | Result |
|---|---|---|
| Solar System Word Find | 16 rows x 14 columns, frame only, no cell lines | all 224 letters read correctly; 12 of 13 words found; MARS is not in the grid |
| Beispiel eines Suchsels | 12 x 12, cell lines, grey cells | all 144 letters read correctly (the umlaut A is read as A); 3 of 3 words found |
| Sopa de letras (AVES) | 15 x 15, picture only 393 px wide, cells about 26 px, a small digit in every cell | letters read wrongly. Before the guard of 26/12 the word LORO was reported although it is not there; with the guard (Config.max_unclear) the system stays in READ, shows "letters not clear - move closer" and reports no word |
| Mots meles 1 | 17 x 19 | no grid reported (larger than the 16 x 16 limit of the project) |
| Pupiletras 2 | 25 columns | no grid reported (larger than the limit) |
| Photo of a wall puzzle | lower-case letters | grid found, letters read wrongly, no word reported; with the guard the system stays in READ (the project covers capital letters only) |

The letters of the first two pictures were compared by eye with the pictures.
