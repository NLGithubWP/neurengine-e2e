DROP TABLE IF EXISTS feat2_ctr_1;
CREATE TABLE feat2_ctr_1 AS
SELECT row_number() OVER (ORDER BY w.adid, w.ts) AS rid, w.adid, w.ts, w.split, w.label_ctr AS target, price, iscontext, categoryid, locationid, title_len, cat_level, cat_parent, loc_region, loc_city, ss_impr_all, ss_click_all, ss_ctr_all, ss_avgpos_all, ss_avghistctr_all, ss_impr_7d, ss_click_7d, vs_visit_all, vs_visit_7d, pr_all,
       coalesce(r.n_intent_impr, 0) AS rf_intent_impr, coalesce(r.n_intent_click, 0) AS rf_intent_click,
       coalesce(r.n_intent_users, 0) AS rf_intent_users
FROM w_task_1 w LEFT JOIN rf_intent_h1 r ON r.adid = w.adid AND r.ts = w.ts;
ALTER TABLE feat2_ctr_1 ADD PRIMARY KEY (rid);
ANALYZE feat2_ctr_1;
DROP TABLE IF EXISTS feat2_ctr_3;
CREATE TABLE feat2_ctr_3 AS
SELECT row_number() OVER (ORDER BY w.adid, w.ts) AS rid, w.adid, w.ts, w.split, w.label_ctr AS target, price, iscontext, categoryid, locationid, title_len, cat_level, cat_parent, loc_region, loc_city, ss_impr_all, ss_click_all, ss_ctr_all, ss_avgpos_all, ss_avghistctr_all, ss_impr_7d, ss_click_7d, vs_visit_all, vs_visit_7d, pr_all,
       coalesce(r.n_intent_impr, 0) AS rf_intent_impr, coalesce(r.n_intent_click, 0) AS rf_intent_click,
       coalesce(r.n_intent_users, 0) AS rf_intent_users
FROM w_task_3 w LEFT JOIN rf_intent_h3 r ON r.adid = w.adid AND r.ts = w.ts;
ALTER TABLE feat2_ctr_3 ADD PRIMARY KEY (rid);
ANALYZE feat2_ctr_3;
DROP TABLE IF EXISTS feat2_ctr_7;
CREATE TABLE feat2_ctr_7 AS
SELECT row_number() OVER (ORDER BY w.adid, w.ts) AS rid, w.adid, w.ts, w.split, w.label_ctr AS target, price, iscontext, categoryid, locationid, title_len, cat_level, cat_parent, loc_region, loc_city, ss_impr_all, ss_click_all, ss_ctr_all, ss_avgpos_all, ss_avghistctr_all, ss_impr_7d, ss_click_7d, vs_visit_all, vs_visit_7d, pr_all,
       coalesce(r.n_intent_impr, 0) AS rf_intent_impr, coalesce(r.n_intent_click, 0) AS rf_intent_click,
       coalesce(r.n_intent_users, 0) AS rf_intent_users
FROM w_task_7 w LEFT JOIN rf_intent_h7 r ON r.adid = w.adid AND r.ts = w.ts;
ALTER TABLE feat2_ctr_7 ADD PRIMARY KEY (rid);
ANALYZE feat2_ctr_7;
