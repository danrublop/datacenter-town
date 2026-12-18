# Town v0 plan

The first town for the v2 sim. A daily-life town: everyone has a home and a place to be during the day, and the layout decides who runs into whom. It has no datacenter site, council, hearing or building stages; those come later, once the town and personas work.

Decisions so far:
- The map's job is daily life.
- The map is built from a simple file by a script.
- The rules are private homes, opening hours and travel time.
- There are 8 residents with 8 homes.

## 1. Layout (about 50 × 36 tiles)

```
 +------------------------------------------------------------+
 |  Whitaker farm (Tom)        ~~~ creek ~~~      Park          |
 |   house, barn, fields                         benches, path  |
 |                                                              |
 |  Ridge Road (houses)                                         |
 |   Nguyen house (Rachel)   Williams house (Marcus)            |
 |   Chen house (Elena)                                         |
 |                                                              |
 |  ======================= Main Street ======================  |
 |   Town hall   Library   Cafe   Brooks shop   Market   Pub    |
 |   School                                                     |
 |   Apartments: Denise, Maya, Luis   Co-living house: Aisha    |
 |                                                              |
 |  ======================= Rail Avenue ======================  |
 |   Union hall            Utility office                       |
 +------------------------------------------------------------+
```

Distances are deliberate:
- The three Main Street apartments (Denise, Maya, Luis) sit near the cafe, pub and market, so those three run into everyone.
- Tom's farm is the far edge, so he meets people mostly at the market.
- Ridge Road is in between: families who meet at the school and the park.
- Rail Avenue workplaces pull Luis and Elena to the opposite side from the farm.

## 2. Places

| Place | Kind | Owner | Hours | Who goes |
|---|---|---|---|---|
| 8 homes (above) | home | resident or family | always | owner, plus invited guests |
| Cafe | shared | Main St | 7am–6pm | Maya and Aisha work here; anyone |
| Pub | shared | Main St | 4pm–12am | evenings, anyone |
| Market | shared | Main St | 8am–7pm | Tom mornings, anyone |
| Brooks shop | workplace | Denise | 9am–6pm, Mon–Sat | Denise; customers |
| Library | public | town | 9am–8pm | anyone; has a meeting room |
| Town hall | public | town | 9am–5pm, weekdays | notices, errands |
| School | workplace | town | 7:30am–4pm, weekdays | Rachel |
| Park | public | town | always | Aisha, families, walks |
| Union hall | workplace | union | 6am–6pm | Luis |
| Utility office | workplace | utility | 8am–5pm, weekdays | Elena |
| Whitaker farm | home and work | Tom | always (private) | Tom |

Marcus, an organizer, has no fixed workplace. He moves between the library, cafe and pub, which makes him the connector.

## 3. Rules

1. **Private homes.** A resident enters only their own home unless the owner invites them in a conversation. The location picker never offers someone else's home.
2. **Opening hours.** A closed place can't be picked. Anyone still inside at closing time is moved out on their next step.
3. **Travel time.** Agents already walk one tile per step, so distance costs time without new code. At 10-second steps, crossing the town takes about 8 sim minutes. Arriving late or leaving early becomes possible.

All three rules are enforced in code, not the prompt, in the v2 copy of the location picker. The v1 sim is untouched.

## 4. Map file and compiler

`town.toml` (readable, parsed by the stdlib `tomllib`) lists each place:
- its name and kind;
- its rectangle on the grid;
- its rooms;
- the objects in each room (bed, desk, counter, table);
- its owner and hours.

Roads are rectangles too.

A script, `build_town.py`, writes everything `maze.py` already reads, in the same layout as `the_ville/matrix/`:
- `maze_meta_info.json`;
- the block lists: `special_blocks/{world,sector,arena,game_object,spawning_location}_blocks.csv`;
- the grids: `maze/{collision,sector,arena,game_object,spawning_location}_maze.csv`;
- a Tiled JSON map for the frontend, in plain tiles: floor colour per kind, walls, a road, a door gap and one sprite per object.

Hours and owners go in a small `places.json` that the v2 location picker reads.

Check: `maze.py` loads the new town with no errors, every room is reachable from every road by the path finder, and the frontend draws it.

## 5. Build order

1. Write `town.toml` for the layout above. Check: render it as ASCII and compare with the sketch.
2. Write `build_town.py`. Check: `maze.py` loads the output, and every home and workplace is reachable.
3. Write the Tiled JSON visual. Check: the frontend shows the town with 8 residents placed in their homes.
4. Copy the location picker for v2 and add the three rules. Check: a short run with no one in someone else's home and no one in a closed place.
5. Wire in the persona module (built in parallel on this branch).

## Later, not now

- A datacenter site, or replacing a parcel.
- The council, the hearing and the civic calendar.
- Building stages and their effects.
- More residents.
- Capacity limits.
