-- public.country определение

-- Drop table

-- DROP TABLE public.country;

CREATE TABLE public.country (
	country_code text NOT NULL,
	"name" text NULL,
	CONSTRAINT country_country_code_not_null NOT NULL country_code,
	CONSTRAINT country_pkey PRIMARY KEY (country_code)
);


-- public.feature_class определение

-- Drop table

-- DROP TABLE public.feature_class;

CREATE TABLE public.feature_class (
	feature_class text NOT NULL,
	description text NOT NULL,
	CONSTRAINT feature_class_description_not_null NOT NULL description,
	CONSTRAINT feature_class_feature_class_not_null NOT NULL feature_class,
	CONSTRAINT feature_class_pkey PRIMARY KEY (feature_class)
);


-- public.timezone определение

-- Drop table

-- DROP TABLE public.timezone;

CREATE TABLE public.timezone (
	timezone text NOT NULL,
	CONSTRAINT timezone_pkey PRIMARY KEY (timezone),
	CONSTRAINT timezone_timezone_not_null NOT NULL timezone
);


-- public.feature_code определение

-- Drop table

-- DROP TABLE public.feature_code;

CREATE TABLE public.feature_code (
	feature_code text NOT NULL,
	feature_class text NULL,
	CONSTRAINT feature_code_feature_code_not_null NOT NULL feature_code,
	CONSTRAINT feature_code_pkey PRIMARY KEY (feature_code),
	CONSTRAINT feature_code_feature_class_fkey FOREIGN KEY (feature_class) REFERENCES public.feature_class(feature_class)
);


-- public.place определение

-- Drop table

-- DROP TABLE public.place;

CREATE TABLE public.place (
	geonameid int4 NOT NULL,
	"name" text NOT NULL,
	asciiname text NULL,
	latitude float8 NOT NULL,
	longitude float8 NOT NULL,
	feature_class text NULL,
	feature_code text NULL,
	country_code text NULL,
	admin1_code text NULL,
	admin2_code text NULL,
	population bigint NULL,
	elevation int2 NULL,
	dem int2 NULL,
	timezone text NULL,
	modification_date date NOT NULL,
	population_outlier bool NOT NULL,
	elevation_outlier bool NOT NULL,
	dem_outlier bool NOT NULL,
	CONSTRAINT place_dem_outlier_not_null NOT NULL dem_outlier,
	CONSTRAINT place_elevation_outlier_not_null NOT NULL elevation_outlier,
	CONSTRAINT place_geonameid_not_null NOT NULL geonameid,
	CONSTRAINT place_latitude_check CHECK (((latitude >= ('-90'::integer)::double precision) AND (latitude <= (90)::double precision))),
	CONSTRAINT place_latitude_not_null NOT NULL latitude,
	CONSTRAINT place_longitude_check CHECK (((longitude >= ('-180'::integer)::double precision) AND (longitude <= (180)::double precision))),
	CONSTRAINT place_longitude_not_null NOT NULL longitude,
	CONSTRAINT place_modification_date_not_null NOT NULL modification_date,
	CONSTRAINT place_name_not_null NOT NULL name,
	CONSTRAINT place_pkey PRIMARY KEY (geonameid),
	CONSTRAINT place_population_outlier_not_null NOT NULL population_outlier,
	CONSTRAINT place_country_code_fkey FOREIGN KEY (country_code) REFERENCES public.country(country_code),
	CONSTRAINT place_feature_class_fkey FOREIGN KEY (feature_class) REFERENCES public.feature_class(feature_class),
	CONSTRAINT place_feature_code_fkey FOREIGN KEY (feature_code) REFERENCES public.feature_code(feature_code),
	CONSTRAINT place_timezone_fkey FOREIGN KEY (timezone) REFERENCES public.timezone(timezone)
);


-- public.alternate_name определение

-- Drop table

-- DROP TABLE public.alternate_name;

CREATE TABLE public.alternate_name (
	geonameid int4 NOT NULL,
	alternate_name text NOT NULL,
	CONSTRAINT alternate_name_alternate_name_not_null NOT NULL alternate_name,
	CONSTRAINT alternate_name_geonameid_not_null NOT NULL geonameid,
	CONSTRAINT alternate_name_pkey PRIMARY KEY (geonameid, alternate_name),
	CONSTRAINT alternate_name_geonameid_fkey FOREIGN KEY (geonameid) REFERENCES public.place(geonameid)
);