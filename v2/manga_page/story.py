"""The story of "The New Kid": which generated picture goes in each panel, and its lettering.
Picture refs: a number = pics.npy, "b<number>" = picsb.npy (see the sheet_*.png contact sheets).
Text: ("say", (x0, y0, x1, y1), words, {"tail": (x, y)}) for a speech bubble,
      ("box", (x0, y0, x1, y1), words) for a caption, ("sfx", (x, y, 0, 0), words, {"angle": a}).
All positions are fractions of the panel's width and height."""

COVER = {"pic": 220, "tagline": "First day. New school. One strange promise."}

PAGES = [
    # ---- page 1: the new kid meets Aiko
    {"rows": [
        [{"pic": 239, "text": [("box", (.03, .03, .62, .20), "APRIL. FIRST DAY AT A NEW SCHOOL.", {"size": 21})]},
         {"pic": 21, "text": [("say", (.04, .05, .54, .36), "EVERYONE ALREADY HAS FRIENDS...", {"tail": (.52, .40)})]}],
        [{"pic": 220, "text": [("say", (.30, .02, .99, .42), "HEY! YOU'RE THE NEW KID?", {"tail": (.60, .52)})]},
         {"pic": 151, "text": [("say", (.02, .02, .55, .34), "EH?! ME?", {"tail": (.60, .38), "size": 24})]},
         {"pic": 308, "text": [("say", (.01, .02, .66, .44), "I'M AIKO. I SIT BEHIND YOU.", {"tail": (.45, .54)}),
                               ("sfx", (.40, .68, 0, 0), "BA-DUMP", {"size": 26, "angle": 12})]}],
        [{"pic": 303, "text": [("say", (.55, .03, .97, .33), "B-BEHIND ME?!", {"tail": (.50, .36), "size": 24})]},
         {"pic": 207, "text": [("box", (.03, .04, .40, .36), "AND THAT'S HOW MY LONGEST YEAR BEGAN.")]}],
    ]},
    # ---- page 2: lunch, a warning, a summons
    {"rows": [
        [{"pic": 247, "text": [("box", (.03, .03, .30, .16), "LUNCH BREAK."),
                               ("say", (.30, .04, .97, .34), "SO YOU'RE THE NEW GUY?", {"tail": (.20, .50), "size": 24})]},
         {"pic": 84, "text": [("say", (.50, .02, .98, .34), "HAHA... YEAH. I'M KENJI.", {"tail": (.40, .60)})]}],
        [{"pic": 221, "text": [("say", (.01, .02, .62, .40), "AIKO NEVER TALKS TO NEW PEOPLE.", {"tail": (.45, .50)})]},
         {"pic": 89, "text": [("say", (.02, .60, .60, .97), "...SHE DOESN'T?", {"tail": (.48, .52)})]},
         {"pic": 286, "text": [("box", (.03, .03, .55, .17), "MEANWHILE...", {"size": 20}),
                               ("say", (.40, .62, .99, .97), "FINALLY... I FOUND HIM.", {"tail": (.55, .55), "size": 20})]}],
        [{"pic": 129, "text": [("say", (.02, .03, .56, .34), "KENJI-KUN. AFTER SCHOOL. THE ROOFTOP.", {"tail": (.58, .40)})]},
         {"pic": 2, "text": [("say", (.52, .06, .98, .36), "R-ROOFTOP?!", {"tail": (.46, .42), "size": 26}),
                             ("sfx", (.52, .44, 0, 0), "GULP", {"size": 30, "angle": -10}),
                             ("box", (.52, .84, .97, .96), "TO BE CONTINUED...", {"size": 20})]}],
    ]},
    # ---- page 3: the rooftop
    {"rows": [
        [{"pic": "b61", "text": [("box", (.03, .03, .55, .18), "AFTER SCHOOL. THE ROOFTOP."),
                                 ("say", (.45, .20, .97, .45), "H-HELLO?", {"tail": (.75, .55), "size": 26})]},
         {"pic": "b31", "text": [("say", (.02, .66, .56, .97), "YOU CAME.", {"tail": (.45, .45), "size": 26}),
                                 ("sfx", (.55, .08, 0, 0), "FWOOSH", {"size": 32, "angle": -8})]}],
        [{"pic": "b474", "text": [("say", (.40, .60, .99, .98), "S-SO... WHAT'S THIS ABOUT?", {"tail": (.55, .55)})]},
         {"pic": "b369", "text": [("say", (.01, .01, .62, .36), "DON'T YOU REMEMBER ME?", {"tail": (.45, .45)})]},
         {"pic": "b335", "text": [("say", (.02, .64, .60, .98), "...REMEMBER YOU?", {"tail": (.45, .60)})]}],
        [{"pic": "b263", "text": [("say", (.40, .64, .99, .98), "TEN YEARS AGO. THE SUMMER FESTIVAL.", {"tail": (.45, .60)})]},
         {"pic": "b285", "text": [("say", (.03, .28, .50, .62), "...THE FESTIVAL?", {"tail": (.52, .62)})]}],
    ]},
    # ---- page 4: the memory
    {"rows": [
        [{"pic": "b209", "fx": ("memory",), "text": [("box", (.58, .03, .97, .17), "TEN YEARS AGO."),
                                                     ("say", (.02, .02, .55, .30), "LOOK! FIREWORKS!", {"tail": (.50, .45)})]},
         {"pic": "b481", "fx": ("memory",), "text": [("say", (.02, .08, .56, .48), "I'M MOVING AWAY TOMORROW...", {"tail": (.60, .45)})]}],
        [{"pic": "b476", "fx": ("memory",), "text": [("say", (.01, .01, .62, .38), "THEN I'LL FIND YOU!", {"tail": (.60, .44)})]},
         {"pic": "b331", "fx": ("memory",), "text": [("say", (.44, .02, .99, .44), "PROMISE?", {"tail": (.28, .55), "size": 26})]},
         {"pic": "b491", "fx": ("memory",), "text": [("say", (.01, .02, .56, .36), "PROMISE!", {"tail": (.55, .45), "size": 26})]}],
        [{"pic": "b510", "fx": ("memory",), "text": [("box", (.03, .03, .48, .17), "WE WERE SIX."),
                                                     ("say", (.40, .18, .98, .46), "PINKY PROMISE!", {"tail": (.62, .62)})]},
         {"pic": "b278", "text": [("say", (.02, .62, .62, .98), "YOU'RE... THE FIREWORK GIRL?!", {"tail": (.40, .50)}),
                                  ("sfx", (.62, .06, 0, 0), "DOKI", {"size": 34, "angle": 10})]}],
    ]},
    # ---- page 5: the answer
    {"rows": [
        [{"pic": "b386", "text": [("say", (.01, .60, .56, .99), "YOU PROMISED TO FIND ME. SO I FOUND YOU INSTEAD.", {"tail": (.42, .56)})]},
         {"pic": "b336", "text": [("say", (.01, .02, .50, .40), "I'M SORRY... I FORGOT.", {"tail": (.42, .46)})]}],
        [{"pic": "b135", "text": [("say", (.01, .60, .62, .99), "IT'S OKAY. YOU REMEMBER NOW.", {"tail": (.35, .55)})]},
         {"pic": "b301", "text": [("say", (.38, .60, .99, .99), "WAIT... IS THAT WHY YOU SIT BEHIND ME?", {"tail": (.45, .56)})]},
         {"pic": "b14", "text": [("say", (.02, .02, .70, .38), "NO. THAT'S JUST THE SEATING PLAN.", {"tail": (.55, .46)})]}],
        [{"pic": "b102", "text": [("box", (.03, .03, .62, .17), "MEANWHILE, BEHIND THE DOOR..."),
                                  ("say", (.03, .20, .60, .48), "THE NEW KID HAS A GIRLFRIEND?!", {"tail": (.40, .62)})]},
         {"pic": "b193", "text": [("say", (.48, .04, .98, .42), "...MAYBE THIS SCHOOL ISN'T SO BAD.", {"tail": (.45, .42)}),
                                  ("box", (.62, .86, .97, .97), "THE END")]}],
    ]},
]
