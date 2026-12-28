-- user-intent feature for horizon 1: impressions in the last 7 days whose user searched the ad's
-- parent category in region 18 during the 2 days before (normalized schema, multi-hop m:n)
DROP TABLE IF EXISTS rf_intent_h1;
CREATE TABLE rf_intent_h1 AS
SELECT k.adid, k.ts, count(*) AS n_intent_impr, sum(ss.isclick) AS n_intent_click, count(DISTINCT si.userid) AS n_intent_users
FROM w_task_1 k, adsinfo a, s_cat acat, searchstream ss, searchinfo si, userinfo u,
     searchinfo si2, s_loc sl2, s_city sc2, s_region sr2, s_cat scat2
WHERE k.adid = a.adid AND a.categoryid = acat.categoryid
  AND ss.adid = a.adid AND ss.searchid = si.searchid AND si.userid = u.userid
  AND si2.userid = u.userid AND si2.locationid = sl2.locationid AND sl2.city_key = sc2.city_key
  AND sc2.region_id = sr2.region_id AND si2.categoryid = scat2.categoryid AND scat2.pcat_id = acat.pcat_id
  AND ss.searchdate <= k.ts AND ss.searchdate > k.ts - interval '7 days'
  AND si2.searchdate < si.searchdate AND si2.searchdate >= si.searchdate - interval '2 days'
  AND sr2.region_id = 18 AND u.userdeviceid = 2014
GROUP BY k.adid, k.ts
;
ANALYZE rf_intent_h1;
