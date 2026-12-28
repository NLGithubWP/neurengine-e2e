-- rel-hm stored as a normalized (snowflake) warehouse schema. Lossless: joining
-- s_article / s_customer back to their dimensions reproduces article / customer.
DROP TABLE IF EXISTS s_article, s_department, s_section, s_index, s_index_group, s_garment_group,
  s_product_type, s_product_group, s_colour_group, s_colour_value, s_colour_master, s_graphic,
  s_customer, s_club_status, s_news_freq, s_postal, s_channel, s_date CASCADE;
CREATE TABLE s_index_group AS SELECT index_group_no AS index_group_id, min(index_group_name) AS name FROM article GROUP BY 1;
CREATE TABLE s_index AS SELECT index_code AS index_id, min(index_name) AS name, min(index_group_no) AS index_group_id FROM article GROUP BY 1;
CREATE TABLE s_section AS SELECT section_no AS section_id, min(section_name) AS name FROM article GROUP BY 1;
CREATE TABLE s_garment_group AS SELECT garment_group_no AS garment_group_id, min(garment_group_name) AS name FROM article GROUP BY 1;
CREATE TABLE s_department AS SELECT department_no AS department_id, min(department_name) AS name, min(section_no) AS section_id, min(index_code) AS index_id, min(garment_group_no) AS garment_group_id FROM article GROUP BY 1;
CREATE TABLE s_product_group AS SELECT row_number() OVER (ORDER BY product_group_name) AS product_group_id, product_group_name AS name FROM (SELECT DISTINCT product_group_name FROM article) x;
CREATE TABLE s_product_type AS SELECT a.product_type_no AS product_type_id, min(a.product_type_name) AS name, min(g.product_group_id) AS product_group_id FROM article a JOIN s_product_group g ON g.name = a.product_group_name GROUP BY 1;
CREATE TABLE s_colour_group AS SELECT colour_group_code AS colour_group_id, min(colour_group_name) AS name FROM article GROUP BY 1;
CREATE TABLE s_colour_value AS SELECT perceived_colour_value_id AS colour_value_id, min(perceived_colour_value_name) AS name FROM article GROUP BY 1;
CREATE TABLE s_colour_master AS SELECT perceived_colour_master_id AS colour_master_id, min(perceived_colour_master_name) AS name FROM article GROUP BY 1;
CREATE TABLE s_graphic AS SELECT graphical_appearance_no AS graphic_id, min(graphical_appearance_name) AS name FROM article GROUP BY 1;
CREATE TABLE s_article AS SELECT article_id, product_code, product_type_no AS product_type_id, graphical_appearance_no AS graphic_id,
  colour_group_code AS colour_group_id, perceived_colour_value_id AS colour_value_id, perceived_colour_master_id AS colour_master_id,
  department_no AS department_id FROM article;
CREATE TABLE s_club_status AS SELECT row_number() OVER (ORDER BY v) AS club_status_id, v AS name FROM (SELECT DISTINCT coalesce(club_member_status, 'UNKNOWN') AS v FROM customer) x;
CREATE TABLE s_news_freq AS SELECT row_number() OVER (ORDER BY v) AS news_freq_id, v AS name FROM (SELECT DISTINCT coalesce(fashion_news_frequency, 'UNKNOWN') AS v FROM customer) x;
CREATE TABLE s_postal AS SELECT row_number() OVER (ORDER BY v) AS postal_id, v AS postal_code FROM (SELECT DISTINCT coalesce(postal_code, '') AS v FROM customer) x;
CREATE TABLE s_customer AS SELECT c.customer_id, c.fn, c.active, cs.club_status_id, nf.news_freq_id, c.age, p.postal_id
  FROM customer c JOIN s_club_status cs ON cs.name = coalesce(c.club_member_status, 'UNKNOWN')
  JOIN s_news_freq nf ON nf.name = coalesce(c.fashion_news_frequency, 'UNKNOWN')
  JOIN s_postal p ON p.postal_code = coalesce(c.postal_code, '');
CREATE TABLE s_channel (channel_id bigint PRIMARY KEY, name text);
INSERT INTO s_channel VALUES (1, 'store'), (2, 'online');
CREATE TABLE s_date AS SELECT d::timestamp AS t_dat, extract(year FROM d)::int AS year, extract(month FROM d)::int AS month,
  extract(week FROM d)::int AS week, extract(isodow FROM d)::int AS dow, extract(isodow FROM d) >= 6 AS weekend
  FROM generate_series('2018-09-01'::date, '2020-12-31'::date, '1 day') d;
ALTER TABLE s_index_group ADD PRIMARY KEY (index_group_id);
ALTER TABLE s_index ADD PRIMARY KEY (index_id);
ALTER TABLE s_section ADD PRIMARY KEY (section_id);
ALTER TABLE s_garment_group ADD PRIMARY KEY (garment_group_id);
ALTER TABLE s_department ADD PRIMARY KEY (department_id);
ALTER TABLE s_product_group ADD PRIMARY KEY (product_group_id);
ALTER TABLE s_product_type ADD PRIMARY KEY (product_type_id);
ALTER TABLE s_colour_group ADD PRIMARY KEY (colour_group_id);
ALTER TABLE s_colour_value ADD PRIMARY KEY (colour_value_id);
ALTER TABLE s_colour_master ADD PRIMARY KEY (colour_master_id);
ALTER TABLE s_graphic ADD PRIMARY KEY (graphic_id);
ALTER TABLE s_article ADD PRIMARY KEY (article_id);
ALTER TABLE s_club_status ADD PRIMARY KEY (club_status_id);
ALTER TABLE s_news_freq ADD PRIMARY KEY (news_freq_id);
ALTER TABLE s_postal ADD PRIMARY KEY (postal_id);
ALTER TABLE s_customer ADD PRIMARY KEY (customer_id);
ALTER TABLE s_date ADD PRIMARY KEY (t_dat);
CREATE INDEX ON s_article (department_id);
CREATE INDEX ON s_article (product_type_id);
CREATE INDEX ON s_article (colour_value_id);
CREATE INDEX ON s_customer (club_status_id);
CREATE INDEX ON s_customer (postal_id);
ANALYZE s_index_group; ANALYZE s_index; ANALYZE s_section; ANALYZE s_garment_group; ANALYZE s_department;
ANALYZE s_product_group; ANALYZE s_product_type; ANALYZE s_colour_group; ANALYZE s_colour_value; ANALYZE s_colour_master;
ANALYZE s_graphic; ANALYZE s_article; ANALYZE s_club_status; ANALYZE s_news_freq; ANALYZE s_postal; ANALYZE s_customer;
ANALYZE s_channel; ANALYZE s_date;
