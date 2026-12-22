----------------------------------------------------------
--		COMP9311 25T1 
-- 		Project AutoTest File
-- 		MyMyUNSW Check
----------------------------------------------------------

SET client_min_messages TO WARNING;

create or replace function
	proj1_table_exists(tname text) returns boolean
as $$
declare
	_check integer := 0;
begin
	select count(*) into _check from pg_class
	where relname=tname and relkind='r';
	return (_check = 1);
end;
$$ language plpgsql;

create or replace function
	proj1_view_exists(tname text) returns boolean
as $$
declare
	_check integer := 0;
begin
	select count(*) into _check from pg_class
	where relname=tname and relkind='v';
	return (_check = 1);
end;
$$ language plpgsql;

create or replace function
	proj1_function_exists(tname text) returns boolean
as $$
declare
	_check integer := 0;
begin
	select count(*) into _check from pg_proc
	where proname=tname;
	return (_check > 0);
end;
$$ language plpgsql;

--------------------------------------------------------------
-- proj1_check_result:
-- determines appropriate message, based on count of
-- excess and missing tuples in user output vs expected output
--------------------------------------------------------------

create or replace function
	proj1_check_result(_res text,nexcess integer, nmissing integer) returns text
as $$
begin
	if (nexcess = 0 and nmissing = 0) then
		return left(_res,-9) || ': correct';
	elsif (nexcess > 0 and nmissing = 0) then
		return left(_res,-9) || ': too many result tuples';
	elsif (nexcess = 0 and nmissing > 0) then
		return left(_res,-9) || ': missing result tuples';
	elsif (nexcess > 0 and nmissing > 0) then
		return left(_res,-9) || ': incorrect result tuples';
	end if;
end;
$$ language plpgsql;

--------------------------------------------------------------
-- proj1_check:
-- * compares output of user view/function against expected output
-- * returns string (text message) containing analysis of results
--------------------------------------------------------------

create or replace function
	proj1_check(_type text, _name text, _res text, _query text) returns text
as $$
declare
	nexcess integer;
	nmissing integer;
	excessQ text;
	missingQ text;
begin
	if (_type = 'view' and not proj1_view_exists(_name)) then
		return 'No '||_name||' view; did it load correctly?';
	elsif (_type = 'function' and not proj1_function_exists(_name)) then
		return 'No '||_name||' function; did it load correctly?';
	elsif (not proj1_table_exists(_res)) then
		return _res||': No expected results!';
	else
		excessQ := 'select count(*) '||
				 'from (('||_query||') except '||
				 '(select * from '||_res||')) as X';
		-- raise notice 'Q: %',excessQ;
		execute excessQ into nexcess;
		missingQ := 'select count(*) '||
					'from ((select * from '||_res||') '||
					'except ('||_query||')) as X';
		-- raise notice 'Q: %',missingQ;
		execute missingQ into nmissing;
		return proj1_check_result(_res,nexcess,nmissing);
	end if;
	return '???';
end;
$$ language plpgsql;

--------------------------------------------------------------
-- proj1_rescheck:
-- * compares output of user function against expected result
-- * returns string (text message) containing analysis of results
--------------------------------------------------------------

create or replace function
	proj1_rescheck(_type text, _name text, _res text, _query text) returns text
as $$
declare
	_sql text;
	_chk boolean;
begin
	if (_type = 'function' and not proj1_function_exists(_name)) then
		return 'No '||_name||' function; did it load correctly?';
	elsif (_res is null) then
		_sql := 'select ('||_query||') is null';
		-- raise notice 'SQL: %',_sql;
		execute _sql into _chk;
		-- raise notice 'CHK: %',_chk;
	else
		_sql := 'select ('||_query||') = '||quote_literal(_res);
		-- raise notice 'SQL: %',_sql;
		execute _sql into _chk;
		-- raise notice 'CHK: %',_chk;
	end if;
	if (_chk) then
		return 'correct';
	else
		return 'incorrect result';
	end if;
end;
$$ language plpgsql;

--------------------------------------------------------------
-- check_all:
-- * run all of the checks and return a table of results
--------------------------------------------------------------

drop type if exists TestingResult cascade;
create type TestingResult as (test text, result text);

create or replace function
	check_all() returns setof TestingResult
as $$
declare
	i int;
	testQ text;
	result text;
	out TestingResult;
	tests text[] := array['q1', 'q2', 'q3', 'q4', 'q5','q6','q7','q8',
	'q9a','q9b','q9c','q9d','q9e','q9f',
	'q10a','q10b','q10c','q10d','q10e','q10f'];
begin
	for i in array_lower(tests,1) .. array_upper(tests,1)
	loop
		testQ := 'select check_'||tests[i]||'()';
		execute testQ into result;
		out := (tests[i],result);
		return next out;
	end loop;
	return;
end;
$$ language plpgsql;


--------------------------------------------------------------
-- Check functions for specific test-cases in Project 1
--------------------------------------------------------------
create or replace function check_q1() returns text
as $chk$
select proj1_check('view','q1','q1_expected',
									 $$select * from q1$$)
$chk$ language sql;

create or replace function check_q2() returns text
as $chk$
select proj1_check('view','q2','q2_expected',
									 $$select * from q2$$)
$chk$ language sql;

create or replace function check_q3() returns text
as $chk$
select proj1_check('view','q3','q3_expected',
									 $$select * from q3$$)
$chk$ language sql;

create or replace function check_q4() returns text
as $chk$
select proj1_check('view','q4','q4_expected',
									 $$select * from q4$$)
$chk$ language sql;

create or replace function check_q5() returns text
as $chk$
select proj1_check('view','q5','q5_expected',
									 $$select * from q5$$)
$chk$ language sql;

create or replace function check_q6() returns text
as $chk$
select proj1_check('view','q6','q6_expected',
									 $$select * from q6$$)
$chk$ language sql;

create or replace function check_q7() returns text
as $chk$
select proj1_check('view','q7','q7_expected',
									 $$select * from q7$$)
$chk$ language sql;

create or replace function check_q8() returns text
as $chk$
select proj1_check('view','q8','q8_expected',
									 $$select * from q8$$)
$chk$ language sql;

----------------------------------------------------------
--
--  postgresql function
--
----------------------------------------------------------

-- Q9
create or replace function check_q9a() returns text
as $chk$
select proj1_check('function','q9','q9a_expected',
									 $$select q9(2245998)$$)
$chk$ language sql;

create or replace function check_q9b() returns text
as $chk$
select proj1_check('function','q9','q9b_expected',
									 $$select q9(3022731)$$)
$chk$ language sql;

create or replace function check_q9c() returns text
as $chk$
select proj1_check('function','q9','q9c_expected',
									 $$select q9(3273164)$$)
$chk$ language sql;

create or replace function check_q9d() returns text
as $chk$
select proj1_check('function','q9','q9d_expected',
									 $$select q9(3077250)$$)
$chk$ language sql;
create or replace function check_q9e() returns text
as $chk$
select proj1_check('function','q9','q9e_expected',
									 $$select q9(2250217)$$)
$chk$ language sql;
create or replace function check_q9f() returns text
as $chk$
select proj1_check('function','q9','q9f_expected',
									 $$select q9(2223134)$$)
$chk$ language sql;

-- Q10
create or replace function check_q10a() returns text
as $chk$
select proj1_check('function','q10','q10a_expected',
									 $$select q10(2245998)$$)
$chk$ language sql;

create or replace function check_q10b() returns text
as $chk$
select proj1_check('function','q10','q10b_expected',
									 $$select q10(3022731)$$)
$chk$ language sql;

create or replace function check_q10c() returns text
as $chk$
select proj1_check('function','q10','q10c_expected',
									 $$select q10(3273164)$$)
$chk$ language sql;

create or replace function check_q10d() returns text
as $chk$
select proj1_check('function','q10','q10d_expected',
									 $$select q10(2250217)$$)
$chk$ language sql;

create or replace function check_q10e() returns text
as $chk$
select proj1_check('function','q10','q10e_expected',
									 $$select q10(2246925)$$)
$chk$ language sql;

create or replace function check_q10f() returns text
as $chk$
select proj1_check('function','q10','q10f_expected',
									 $$select q10(2246995)$$)
$chk$ language sql;

----------------------------------------------------------
-- Tables of expected results for test cases
----------------------------------------------------------

drop table if exists q1_expected;
create table q1_expected (
	subject_code character(8)
);

drop table if exists q2_expected;
create table q2_expected (
	course_id integer
);

drop table if exists q3_expected;
create table q3_expected (
	unsw_id integer
);

drop table if exists q4_expected;
create table q4_expected (
	course_id integer, avg_mark numeric
);

drop table if exists q5_expected;
create table q5_expected (
	course_id integer, student_names longname, highest_mark numeric
);

drop table if exists q6_expected;
create table q6_expected (
	subject_id integer, year integer, room_id integer, usage_count integer
);

drop table if exists q7_expected;
create table q7_expected (
	student_id integer, orgunit_id integer, program_id integer, obtain_days integer
);

drop table if exists q8_expected;
create table q8_expected (
	staff_id integer, student_id integer, teach_times integer
);


drop table if exists q9a_expected;
create table q9a_expected (
	q9 text
);

drop table if exists q9b_expected;
create table q9b_expected (
	q9 text
);

drop table if exists q9c_expected;
create table q9c_expected (
	q9 text
);

drop table if exists q9d_expected;
create table q9d_expected (
	q9 text
);

drop table if exists q9e_expected;
create table q9e_expected (
	q9 text
);

drop table if exists q9f_expected;
create table q9f_expected (
	q9 text
);
drop table if exists q10a_expected;
create table q10a_expected (
	q10 text
);

drop table if exists q10b_expected;
create table q10b_expected (
	q10 text
);

drop table if exists q10c_expected;
create table q10c_expected (
	q10 text
);

drop table if exists q10d_expected;
create table q10d_expected (
	q10 text
);
drop table if exists q10e_expected;
create table q10e_expected (
	q10 text
);

drop table if exists q10f_expected;
create table q10f_expected (
	q10 text
);


-- ( )+\|+( )+

COPY q1_expected (subject_code) FROM stdin;
BIOM5001
BIOM5003
BIOM5910
BIOM5911
BIOM5930
BIOM5932
BIOM5941
BIOM5950
BIOM5951
BIOM5960
BIOM5961
BIOM5971
CEIC5001
CEIC5002
FOOD5117
FOOD5127
FOOD5137
GENE7801
PTRL5013
PTRL5015
\.

COPY q2_expected (course_id) FROM stdin;
29622
45759
66704
63351
29625
56395
\.

COPY q3_expected (unsw_id) FROM stdin;
3262961
3264940
3265375
3269559
\.

COPY q4_expected (course_id, avg_mark) FROM stdin;
45150	84.75
52267	82.60
54231	84.00
66202	92.00
66205	92.00
46611	74.00
17284	77.00
62415	73.00
65661	73.00
18150	76.00
36721	75.50
43703	73.69
47474	89.00
57729	89.00
61460	81.00
67643	79.00
29781	84.33
33500	88.00
40612	84.75
50977	84.00
54713	81.11
64912	90.00
19561	73.36
26955	76.67
33849	75.00
40958	77.09
48035	76.57
55074	77.68
62020	77.67
15034	90.00
20371	71.20
30821	95.00
37974	88.00
41562	86.00
52012	96.00
58958	97.00
65946	95.00
67846	78.50
59369	82.00
66383	85.00
\.

COPY q5_expected (course_id, student_names, highest_mark) FROM stdin;
40958	Alexander Noel Michael	100
41693	Justin Michael James	99
45022	Bern	100
47105	Prem Jude	100
47425	Joseph Michael	100
47884	Abir	99
48035	Sharon Shirley	99
48819	Chek Khoon	100
49019	Nisha	93
49475	Brett Michael Hepburn	97
52145	Qing Dong	98
54474	Chun Hang Jimmy; Geoffrey Richard; Stephanie Wuan Li	98
54911	Ian Matthew; Philip Barry	97
55074	Lucy Chia-Ling	100
55833	Jaspreet Nitasha Kaur	100
56311	Andrew Ronald	99
56391	Geoffrey Richard; Jacqueline Michelle; Timothy Irvine	99
59046	Cassie Yi-Chun; Rajah	100
62020	Chantelle Ruth; Eita Taketau; Lap; Sanghwa	100
62762	Chi-Ying; Hamsa; Natalie Matilda; Simona	97
66061	Emma Eunice; Jason Young	100
\.

COPY q6_expected (subject_id, year, room_id, usage_count) FROM stdin;
20187	2002	360	18
20187	2003	360	18
1884	2004	358	10
7994	2005	551	11
20187	2005	914	12
2054	2006	660	12
2055	2006	659	13
1002	2007	657	14
1863	2007	913	10
2212	2007	877	28
2255	2007	650	8
2054	2008	214	12
2054	2009	259	8
2255	2010	665	13
2054	2011	270	14
1001	2012	534	9
2054	2013	233	8
2054	2013	229	8
\.

COPY q7_expected (student_id, orgunit_id, program_id, obtain_days) FROM stdin;
3190528	17	581	1348
3201523	28	918	97
3081894	30	773	237
3368779	30	773	237
3077447	31	537	237
3149057	31	537	237
3229002	31	537	237
3235624	31	537	237
3268089	31	537	237
3323319	31	537	237
3350381	31	537	237
3359873	31	537	237
3383463	31	537	237
3391015	31	537	237
3300699	31	617	237
3372548	31	895	237
3109296	31	1349	237
3261467	31	1349	237
3274802	31	1349	237
3353257	31	1349	237
3313959	31	6177	237
3318817	31	6177	237
3324813	31	6177	237
3340858	31	6177	237
3288200	38	937	97
5593583	38	937	97
8703950	38	937	97
9117859	38	937	97
3207217	52	533	959
3216678	52	533	959
3221176	52	533	959
3222399	52	533	959
3241517	52	533	959
3245104	52	533	959
3247904	52	533	959
3254359	52	533	959
3282098	52	622	959
1064641	52	638	959
3114188	52	638	959
3220763	52	638	959
3261527	52	638	959
3299677	52	638	959
3206811	52	655	959
3208252	52	655	959
3216644	52	655	959
3241166	52	655	959
3244097	52	655	959
3256841	52	655	959
3265548	52	655	959
3267831	52	655	959
3276884	52	655	959
3299764	52	655	959
3149983	53	905	237
3304822	53	905	237
3108948	64	913	102
3254359	69	794	237
3217913	71	898	238
3183557	75	599	238
3101252	82	915	97
3189076	82	915	97
3364185	82	915	97
3149397	82	916	97
3269758	82	916	97
3321937	82	916	97
3338331	82	916	97
3071519	82	920	97
3315010	82	920	97
3296271	89	929	88
3250044	89	930	88
3261920	89	930	88
3156004	97	6185	238
3293296	97	6185	238
3327891	103	648	237
3262960	106	564	242
3172691	106	678	242
3360267	112	1335	237
3273459	112	6176	237
3187065	113	527	237
3101088	113	6218	237
3155905	113	6218	237
3241999	113	6218	237
3247947	113	6218	237
3258173	113	6218	237
3261365	113	6218	237
3263017	113	6218	237
3283854	113	6218	237
3239364	117	721	88
3224852	133	662	1322
3269531	133	662	1322
3396521	136	625	237
3132303	164	6137	238
3354530	165	908	237
3196200	165	6248	237
3394570	177	946	237
3266069	180	947	237
3109615	183	827	965
3145419	183	827	965
3375717	195	925	97
3211661	208	902	238
3232289	213	727	440
3271337	213	727	440
3290555	217	699	300
3203586	228	922	98
3114924	229	532	1348
3116695	229	532	1348
3160388	229	532	1348
3216769	235	943	237
3231856	235	6135	237
3272964	240	693	321
3332050	240	693	321
3361330	613	717	97
3306123	703	6225	608
3345577	703	6225	608
3328062	1134	679	237
1064501	1134	992	237
2239000	1140	888	594
3380734	1141	935	237
3251140	1141	999	237
3333718	1141	999	237
3348555	1146	919	97
3364983	1146	919	97
3374217	1146	919	97
3398341	1146	919	97
3311499	1208	6192	237
3321331	1208	6192	237
3369987	1208	6192	237
3384270	1208	6192	237
3358212	1209	960	601
3312149	1212	911	237
3366191	1212	911	237
3392164	1212	972	237
3254914	1278	594	97
3378349	1278	594	97
3333917	1342	6190	335
3370364	1342	6190	335
3396555	1342	6190	335
2153404	1350	6219	195
3357645	1416	6118	461
3395301	1416	6214	461
3149281	1455	672	300
3366191	1501	936	237
3245259	1502	698	965
3252827	1502	698	965
3273360	1502	698	965
3278426	1502	698	965
3291577	1502	698	965
3341945	1503	910	237
3121200	1503	959	237
3300699	1503	959	237
3080793	1523	770	237
3219511	1523	770	237
3228236	1523	770	237
3242635	1523	770	237
3263939	1523	770	237
3274220	1523	770	237
3276891	1523	770	237
3335728	1523	770	237
3337176	1523	770	237
3342960	1523	770	237
3364378	1523	770	237
3245380	1544	1324	1756
3066712	1586	6279	244
3242342	1586	6279	244
3429328	1586	6279	244
3450591	1586	6279	244
3459647	1586	6279	244
3278304	1613	893	237
3252459	1613	1003	237
3237915	1613	1004	237
\.

COPY q8_expected (staff_id, student_id, teach_times) FROM stdin;
8019577	3210341	5
8019577	3125713	4
8019577	3254287	4
8019577	3250123	4
8019577	3238624	4
8019577	3230720	4
8019577	3262072	4
8019577	3260338	4
8019577	3246313	4
8019577	3262889	4
8019577	3259533	4
8019577	3209958	4
8019577	3209770	4
8019577	3276689	4
8019577	3267729	4
8019577	3235115	4
8019577	3280886	4
8019577	3237764	4
8019577	3253525	4
8019577	3265751	4
9307611	3223776	6
9307611	3259766	6
9307611	3259218	6
9313012	3210341	3
3075960	3229950	4
3201117	3130695	3
3297330	3317137	3
8479956	3256044	4
8479956	3395248	4
\.

COPY q9a_expected (q9) FROM stdin;
Thomas 1 148
Robyn Elizabeth 1 1
John Anthony 1 1
Jessica 1 9
Catherine Michelle 1 13
Ann 1 2
\.

COPY q9b_expected (q9) FROM stdin;
Timothy David 1 33
Manuel M T 1 5
Kenneth John 1 14
Jacob 1 1
Glenn Barry 1 5
Geoffrey Norman 1 1
Gavin Michael 1 35
Fethi Abderrahmane 1 54
Daniela 1 28
Aleksandar 1 14
\.


COPY q9c_expected (q9) FROM stdin;
Jonathan 2 1
Jason 2 1
Changki 2 5
Benjamin 2 5
\.


COPY q9d_expected (q9) FROM stdin;
Ann Maree 3 13
\.

COPY q9e_expected (q9) FROM stdin;
WARNING: Invalid Student Input [2250217]
\.

COPY q9f_expected (q9) FROM stdin;
Katharine 1 12
Christopher Mathew 1 1
\.

COPY q10a_expected (q10) FROM stdin;
2245998 Art Education 69.95
\.

COPY q10b_expected (q10) FROM stdin;
3022731 Technology & Innovation Mgmt 71.63
3022731 Information Systems 62.60
\.


COPY q10c_expected (q10) FROM stdin;
3273164 Commerce 74.92
3273164 Finance 82.00
\.

COPY q10d_expected (q10) FROM stdin;
2250217 Commerce 67.78
\.

COPY q10e_expected (q10) FROM stdin;
WARNING: Invalid Student Input [2246925]
\.

COPY q10f_expected (q10) FROM stdin;
2246995 Science 72.13
2246995 Petroleum Engineering No WAM Available
2246995 Science 72.50
\.

------- check.sql finished  --------------