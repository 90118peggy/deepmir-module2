"""Expand vintage pilot with explicit session dates and distinct artists."""

import find_data as d

# Separate manifest generation; run after the first fetch has completed.
d.MODERN.append(70229)
d.OLD.extend([16337, 16338, 16339, 42936, 42937, 42938, 62649, 62650, 62651])
d.SOURCES.update(
    {
        "Soda Fountain": (
            "https://freemusicarchive.org/music/Twizzle/Soda_Fountain",
            1999,
            "Album explicitly says recorded over several months in 1999.",
        ),
        "Complete Discography": (
            "https://freemusicarchive.org/music/The_Meta-matics/Complete_Discography",
            1995,
            "Selected track numbers 1–3: album notes tracks 1–16 recorded in 1995 by Guy Picciotto onto 8-track at Pirate House.",
        ),
        "Smoke and Mirrors": (
            "https://freemusicarchive.org/music/Pitchman/Smoke_and_Mirrors",
            1993,
            "Explicit Hat Factory studio recording August 22–23, 1993.",
        ),
    }
)
if __name__ == "__main__":
    d.main()
