------------------------------------------------------
-- COMP9311 25T1 Project 1 
-- SQL and PL/pgSQL Template
-- Name:
-- zID:
------------------------------------------------------

-- Q1:
create or replace view Q1(subject_code)
as
--... SQL statements, possibly using other views/functions defined by you ...
;

-- Q2:
create or replace view Q2(course_id)
as
--... SQL statements, possibly using other views/functions defined by you ...
;

-- Q3:
create or replace view Q3(unsw_id)
as
--... SQL statements, possibly using other views/functions defined by you ...
;

-- Q4:
create or replace view Q4(course_id, avg_mark)
as
--... SQL statements, possibly using other views/functions defined by you ...
;

-- Q5:
create or replace view Q5(course_id, student_names, highest_mark)
as
--... SQL statements, possibly using other views/functions defined by you ...
;

-- Q6:
create or replace view Q6(subject_id, year, room_id, usage_count)
as
--... SQL statements, possibly using other views/functions defined by you ...
;

-- Q7:
create or replace view Q7(student_id, orgunit_id, program_id, obtain_days) 
as
--... SQL statements, possibly using other views/functions defined by you ...
;

-- Q8:
create or replace view Q8(staff_id, student_id, teach_times) 
as
--... SQL statements, possibly using other views/functions defined by you ...
;

-- Q9
create or replace function 
	Q9(unswid integer)  returns setof text
as $$
--... SQL statements, possibly using other views/functions defined by you ...
$$ language plpgsql;


-- Q10
create or replace function 
	Q10(unswid integer) returns setof text
as $$
--... SQL statements, possibly using other views/functions defined by you ...
$$ language plpgsql;