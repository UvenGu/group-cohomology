CXX ?= c++
AR ?= ar
CXXFLAGS ?= -O2 -Wall -Wextra -Wpedantic

SOURCES := group_database.cpp minimal_resolution.cpp resolution_builder.cpp brown_resolution.cpp
OBJECTS := $(SOURCES:.cpp=.o)
LIBRARY := libgroupcohomology.a

.PHONY: all clean
all: $(LIBRARY)

$(LIBRARY): $(OBJECTS)
	$(AR) rcs $@ $^

%.o: %.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++20 -MMD -MP -c $< -o $@

clean:
	$(RM) $(OBJECTS) $(OBJECTS:.o=.d) $(LIBRARY)

-include $(OBJECTS:.o=.d)
