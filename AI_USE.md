# AI use note

## Delegated

I wrote the specification for each step and the agent wrote the code. I am not an engineer and did not write the code by hand.

## Inspected

After each step I checked numbers, not screenshots. I computed measurements by hand from the raw landmark values in pose.csv and compared them with the program output. This was done for depth, back angle and knee position on the difficult video, and for bar over midfoot, depth, back angle and knee position on the common video. I also checked annotated frame positions against pose.csv.

## One mistake caught

The agent reported that it had added a point_types section to the skill file that labels each point as observed or estimated. No such section existed. The observed or estimated rule was hardcoded in Python. It was then added to the yaml and the code was changed to read it.

## Other mistakes caught

1. The skill rejected its own sample because the shoulder was marked required and the plate hid it.
2. A hidden shoulder had visibility 0.998. Visibility is confidence, not a sign that the point is seen.
3. A confidence score flagged correct bar positions as lost. I checked by hand before the fix.
4. A first rule for the suggested bar point picked a background patch over the bar end. It was changed to the strongest circle.
