# Data dictionary: Tutorios student dataset

The student side of the Tutorios learning platform: courses (called Rooms), subscriptions and their renewals, payments, learning progress, quizzes and usage events. No name, email address, phone number or username is stored.

## Task

For every student we look at the FIRST subscription (`subscriptions.csv`, one row per student). Predict `renewed\_within\_30d`: 1 if the student started another subscription (any room), or a completed renewal of this subscription started, between 7 days before and 30 days after the subscription's `expires\_at`, otherwise 0. Metric: ROC AUC. Predict a probability for every row of `sample\_submission.csv`.

`expires\_at` is the end of the last paid period of the subscription. Every table only contains events dated before the student's `subscriptions.expires\_at`, so the renewals that decide the target are not in the files. Train and test are split by student (80 / 20). The test files have the same tables and no target.

## Files

|file|content|
|-|-|
|`train/wilayas.csv`, `test/wilayas.csv`|Reference list of the 58 Algerian wilayas (public geography). Same file in train/ and test/.|
|`train/users.csv`, `test/users.csv`|One row per student (students only, no teachers, no staff). No name, email address, phone number or username is stored.|
|`train/rooms.csv`, `test/rooms.csv`|Courses ('Rooms') sold by teachers. Same file in train/ and test/.|
|`train/plans.csv`, `test/plans.csv`|Subscription plans of a room (scope and duration decide the price). Same file in train/ and test/.|
|`train/subscriptions.csv`, `test/subscriptions.csv`|Exactly one row per student: the student's FIRST subscription. This is the unit of prediction.|
|`train/subscription\_renewals.csv`, `test/subscription\_renewals.csv`|Renewal attempts of that subscription, one row per attempt. A completed row extends the subscription by one more period; the last completed row ends exactly at `subscriptions.expires\_at`. Students whose subscription was never renewed have no row here.|
|`train/payments.csv`, `test/payments.csv`|Every payment attempt of that subscription and of its renewals, online and offline, in one table. Failed, rejected and pending attempts are separate rows.|
|`train/student\_room\_progress.csv`, `test/student\_room\_progress.csv`|Learning progress per student and room, as of the subscription's expires\_at. The subscribed room plus 0 to 2 other rooms.|
|`train/quiz\_attempts.csv`, `test/quiz\_attempts.csv`|Quiz attempts made before the subscription expired.|
|`train/analytics\_events.csv`, `test/analytics\_events.csv`|Product usage events recorded before the subscription expired (some rows are duplicated).|
|`train/train\_labels.csv`|The target of every training student (`subscription\_id`, `user\_id`, `renewed\_within\_30d`).|
|`sample\_submission.csv`|One row per test subscription, prediction column filled with 0.5.|

## Columns

### wilayas

Reference list of the 58 Algerian wilayas (public geography). Same file in train/ and test/.

|column|type|nullable|meaning|allowed values|
|-|-|-|-|-|
|`wilaya\_id`|integer|no|Official wilaya code (public geography, not a person id).|1 to 58|
|`name`|text (public geography)|no|Wilaya name (public geography), ASCII spelling.|one of the 58 wilaya names|
|`region`|category|no|Approximate geographic grouping.|north, hauts\_plateaux, south|

### users

One row per student (students only, no teachers, no staff). No name, email address, phone number or username is stored.

|column|type|nullable|meaning|allowed values|
|-|-|-|-|-|
|`user\_id`|integer (id)|no|Student id.|positive integer, unique|
|`wilaya\_id`|integer|yes|Home wilaya. Join to wilayas.wilaya\_id.|1 to 58, empty when unknown|
|`country\_code`|category|yes|Country calling code of the phone number on the account (the number itself is not published).|+213, +216, +33, +212|
|`created\_at`|timestamp UTC|no|Account creation time, UTC.|YYYY-MM-DD HH:MM:SS|
|`email\_verified`|0/1|no|1 if the email address was confirmed.|0 or 1|
|`has\_phone`|0/1|no|1 if a phone number is set on the account.|0 or 1|
|`bac\_stream`|category|yes|Baccalaureate stream the student declared.|sciences-experimentales, maths-bac, langues-bac, gestion-eco, lettres, tech, arts|
|`device\_type`|category|no|Main device of the student.|android\_app, ios\_app, web\_mobile, web\_desktop|

### rooms

Courses ('Rooms') sold by teachers. Same file in train/ and test/.

|column|type|nullable|meaning|allowed values|
|-|-|-|-|-|
|`room\_id`|integer (id)|no|Room id.|positive integer, unique|
|`teacher\_id`|integer (id)|no|Id of the teacher who owns the room.|positive integer|
|`category`|category|no|Subject category of the room.|mathematiques, physique-chimie, sciences-naturelles, langues, informatique, economie-gestion, histoire-geographie, philosophie-lettres, preparation-bac, preparation-bem|
|`is\_published`|0/1|no|1 if the room is visible in the catalogue.|0 or 1|
|`created\_at`|timestamp UTC|no|Room creation time, UTC.|YYYY-MM-DD HH:MM:SS|
|`n\_items`|integer|no|Number of videos and attachments (playlist items) in the room.|integer >= 3|
|`n\_quizzes`|integer|no|Number of quizzes in the room.|integer >= 1|
|`avg\_rating`|decimal|yes|Average review rating of the room.|2.8 to 5.0, empty when the room has no review|
|`n\_reviews`|integer|no|Number of reviews of the room.|integer >= 0, heavy tailed|

### plans

Subscription plans of a room (scope and duration decide the price). Same file in train/ and test/.

|column|type|nullable|meaning|allowed values|
|-|-|-|-|-|
|`plan\_id`|integer (id)|no|Plan id.|positive integer, unique|
|`room\_id`|integer (id)|no|Room the plan belongs to. Join to rooms.room\_id.|existing room\_id|
|`scope`|category|no|What the plan gives access to: recorded courses only, or the full room (courses and live sessions).|courses, full|
|`price\_dzd`|integer|no|Price of one period of the plan in Algerian dinars, always a multiple of 500 (price tier).|multiple of 500|
|`duration\_months`|category|no|Length of one period of the plan in months (30 days each).|1, 3, 6, 12|
|`is\_featured`|0/1|no|1 if the teacher highlights this plan.|0 or 1|

### subscriptions

Exactly one row per student: the student's FIRST subscription. This is the unit of prediction.

|column|type|nullable|meaning|allowed values|
|-|-|-|-|-|
|`subscription\_id`|integer (id)|no|Subscription id.|positive integer, unique|
|`user\_id`|integer (id)|no|Student. Join to users.user\_id. One row per student.|existing user\_id, unique|
|`room\_id`|integer (id)|no|Subscribed room. Join to rooms.room\_id.|existing room\_id|
|`plan\_id`|integer (id)|no|Chosen plan. Join to plans.plan\_id.|existing plan\_id|
|`starts\_at`|timestamp UTC|no|Subscription start, UTC.|YYYY-MM-DD HH:MM:SS|
|`expires\_at`|timestamp UTC|no|End of the last paid period of the subscription, UTC: starts\_at plus 30 x duration\_months days for the first period and for every completed row of subscription\_renewals. Every other table is cut before this instant.|YYYY-MM-DD HH:MM:SS|
|`status`|category|no|Status of the subscription at expires\_at.|expired, blocked|
|`recurring\_amount`|integer|yes|Amount of the automatic renewal if the student enabled it (equals the plan price).|multiple of 500, empty when no auto renewal|

### subscription\_renewals

Renewal attempts of that subscription, one row per attempt. A completed row extends the subscription by one more period; the last completed row ends exactly at `subscriptions.expires\_at`. Students whose subscription was never renewed have no row here.

|column|type|nullable|meaning|allowed values|
|-|-|-|-|-|
|`renewal\_id`|integer (id)|no|Renewal attempt id.|positive integer, unique|
|`subscription\_id`|integer (id)|no|Renewed subscription. Join to subscriptions.subscription\_id.|existing subscription\_id|
|`plan\_id`|integer (id)|no|Plan of the renewed period. Join to plans.plan\_id.|existing plan\_id|
|`amount\_dzd`|integer|no|Amount of the attempt in dinars, equal to the plan price.|multiple of 500|
|`status`|category|no|Outcome of the attempt. Only a completed attempt extends the subscription.|completed, failed, pending|
|`starts\_at`|timestamp UTC|no|Start of the renewed period, UTC.|YYYY-MM-DD HH:MM:SS|
|`expires\_at`|timestamp UTC|no|End of the renewed period, UTC (starts\_at plus 30 x duration\_months days).|YYYY-MM-DD HH:MM:SS|
|`paid\_at`|timestamp UTC|yes|Time the renewal was paid, UTC. Before starts\_at when the student renewed early.|YYYY-MM-DD HH:MM:SS, empty unless completed|

### payments

Every payment attempt of that subscription and of its renewals, online and offline, in one table. Failed, rejected and pending attempts are separate rows.

|column|type|nullable|meaning|allowed values|
|-|-|-|-|-|
|`payment\_id`|integer (id)|no|Payment attempt id.|positive integer, unique|
|`user\_id`|integer (id)|no|Payer. Join to users.user\_id.|existing user\_id|
|`subscription\_id`|integer (id)|no|Subscription being paid. Join to subscriptions.subscription\_id.|existing subscription\_id|
|`payable\_kind`|category|no|What the attempt pays: the first period of the subscription or a renewal.|subscription, renewal|
|`renewal\_id`|integer (id)|yes|Renewal being paid. Join to subscription\_renewals.renewal\_id.|existing renewal\_id, empty when payable\_kind is subscription|
|`amount\_dzd`|integer|no|Amount of the attempt in dinars, equal to the plan price (price tiers only).|multiple of 500|
|`channel`|category|no|Online card payment or offline payment (receipt checked by the teacher or automatically).|online, offline|
|`processor`|category|no|Payment processor or method.|satim, slickpay, baridimob, ccp, cash|
|`status`|category|no|Attempt outcome. rejected is an offline receipt that was refused.|completed, failed, pending, rejected|
|`paid\_at`|timestamp UTC|yes|Time the payment completed, UTC.|YYYY-MM-DD HH:MM:SS, empty unless completed|
|`failed\_at`|timestamp UTC|yes|Time the attempt failed or was rejected, UTC.|YYYY-MM-DD HH:MM:SS, empty unless failed or rejected|
|`ocr\_confidence`|category|yes|Offline receipts only: confidence of the receipt text recognition. Empty for online payments and cash.|high, medium, low|
|`approved\_by`|category|yes|Offline only: who decided on the receipt. Empty for online payments and pending attempts.|teacher, ai|

### student\_room\_progress

Learning progress per student and room, as of the subscription's expires\_at. The subscribed room plus 0 to 2 other rooms.

|column|type|nullable|meaning|allowed values|
|-|-|-|-|-|
|`user\_id`|integer (id)|no|Student. Join to users.user\_id.|existing user\_id|
|`room\_id`|integer (id)|no|Room. Join to rooms.room\_id.|existing room\_id|
|`total\_items`|integer|no|Items in the room when the student last visited.|integer >= 3|
|`completed\_items`|integer|no|Items the student completed.|0 to total\_items|
|`completion\_percentage`|decimal|no|100 x completed\_items / total\_items, two decimals.|0 to 100|
|`total\_watch\_time\_seconds`|integer|no|Total video watch time in seconds, heavy tailed.|integer >= 0|
|`last\_accessed\_at`|timestamp UTC|yes|Last time the student opened the room before expires\_at, UTC.|YYYY-MM-DD HH:MM:SS, sometimes empty|

### quiz\_attempts

Quiz attempts made before the subscription expired.

|column|type|nullable|meaning|allowed values|
|-|-|-|-|-|
|`attempt\_id`|integer (id)|no|Attempt id.|positive integer, unique|
|`user\_id`|integer (id)|no|Student. Join to users.user\_id.|existing user\_id|
|`room\_id`|integer (id)|no|Room of the quiz. Join to rooms.room\_id.|existing room\_id|
|`quiz\_id`|integer (id)|no|Quiz id (a room has n\_quizzes quizzes).|positive integer|
|`attempt\_number`|integer|no|1 for the first attempt of this student at this quiz, then 2, 3...|integer >= 1|
|`started\_at`|timestamp UTC|no|Attempt start, UTC.|YYYY-MM-DD HH:MM:SS|
|`completed\_at`|timestamp UTC|yes|Attempt end, UTC. Empty for in\_progress attempts.|YYYY-MM-DD HH:MM:SS|
|`total\_time\_ms`|integer|yes|Time spent on the attempt in milliseconds, heavy tailed. Sometimes empty.|integer >= 0|
|`score`|decimal|yes|Points obtained. Empty unless graded.|0 to max\_score|
|`max\_score`|integer|no|Maximum points of the quiz.|10, 20, 30, 50 or 100|
|`status`|category|no|Attempt status.|in\_progress, graded|
|`tab\_switch\_count`|integer|no|Number of times the student left the quiz tab, heavy tailed.|integer >= 0|

### analytics\_events

Product usage events recorded before the subscription expired (some rows are duplicated).

|column|type|nullable|meaning|allowed values|
|-|-|-|-|-|
|`event\_id`|integer (id)|no|Event id.|positive integer, unique|
|`user\_id`|integer (id)|no|Student. Join to users.user\_id.|existing user\_id|
|`event\_type`|category|no|Kind of event.|view, video\_start, video\_complete, attachment\_download, quiz\_start, live\_join, search|
|`room\_id`|integer (id)|yes|Room concerned. Empty for most search events.|existing room\_id|
|`created\_at`|timestamp UTC|no|Event time, UTC.|YYYY-MM-DD HH:MM:SS|
|`device\_type`|category|no|Device of the event.|android\_app, ios\_app, web\_mobile, web\_desktop|

### train/train\_labels.csv

Target of the training students.

|column|type|nullable|meaning|allowed values|
|-|-|-|-|-|
|`subscription\_id`|integer (id)|no|Subscription of the student. Join to subscriptions.subscription\_id.|existing subscription\_id|
|`user\_id`|integer (id)|no|Student. Join to users.user\_id.|existing user\_id|
|`renewed\_within\_30d`|0/1|no|TARGET. 1 if the student started another subscription (any room), or a completed renewal of this subscription started, between 7 days before and 30 days after expires\_at, else 0.|0 or 1|

### sample\_submission.csv

Format of the file to submit.

|column|type|nullable|meaning|allowed values|
|-|-|-|-|-|
|`subscription\_id`|integer (id)|no|Subscription of every test student.|existing test subscription\_id|
|`renewed\_within\_30d`|decimal|no|Your predicted probability that the student renews. Filled with 0.5 in the sample file. Scored with ROC AUC.|0 to 1|



