# G25: what the noise modes encode

A mode is READABLE when one label explains at least half of it (R^2 >= 0.5). Output side: the mode's shape over the possible answers. Input side: what in the nonsense prompt turns the mode up or down.

## Text model g23_parent_d128_L2_n3000_s0: 0 of 16 modes readable on the output side

| Mode | Variance | Output: best byte class (R^2) | Bytes pushed up | Bytes pushed down | Input (R^2) |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.571 | non-ASCII byte (0.418) | `'s' 't' 'e' ' ' 'i' 'a' 'l' 'r'` | `0xeb 0x86 0x8e 0x8f 0x7f 0xf6 0xd4 0xaa` | exact current byte (0.465) |
| 2 | 0.080 | punctuation (0.163) | `',' 0x0a ')' ' ' ';' ']' '.' '}'` | `'r' 't' 'c' 'b' 'n' 'p' 'v' 'a'` | exact current byte (0.517) |
| 3 | 0.050 | capital (0.408) | `0x0a ',' '.' 'e' ';' 'y' ')' 'i'` | `'P' 'N' 'B' 'S' 'M' 'F' 'T' '4'` | exact current byte (0.662) |
| 4 | 0.040 | vowel (0.392) | `'e' 'o' 'a' 'i' 'h' 'A' 'O' 'u'` | `'n' 'g' 'v' 'x' 0x99 's' 'c' 'm'` | exact current byte (0.682) |
| 5 | 0.028 | space (0.036) | `0xe2 ' ' '*' '"' '|' 0x0a 'd' ':'` | `0xa6 0x93 0x9c 0xb2 0xd9 0xa3 0xa7 0x94` | exact current byte (0.487) |
| 6 | 0.018 | digit (0.203) | `'e' 'Q' 'E' 'G' 'M' 0x99 'I' 'T'` | `'1' '4' '<' '3' '|' '[' '0' '8'` | exact current byte (0.416) |
| 7 | 0.013 | newline (0.048) | `'j' '}' '_' 't' '(' 'e' "'" ']'` | `0x0a '-' 'h' '|' '~' ' ' 'y' 'r'` | exact current byte (0.431) |
| 8 | 0.013 | digit (0.163) | `'<' 'r' 'Y' 'g' 'm' '&' '>' 'd'` | `'p' '3' 't' 0x80 '5' '2' '6' 0x0a` | exact current byte (0.407) |
| 9 | 0.012 | consonant (0.03) | `'-' '+' 'b' 'i' 'e' 'f' 'g' 0x9d` | `'r' 'l' 'P' 'x' '}' 'h' '.' 'Q'` | exact current byte (0.502) |
| 10 | 0.009 | vowel (0.037) | `'h' 'k' 't' 'w' '`' '|' 'y' '['` | `'r' 'e' 0x80 'a' 'd' '*' 'l' 'Q'` | exact current byte (0.348) |
| 11 | 0.009 | digit (0.084) | `'y' '2' 'k' 0x99 'M' '1' 'd' 0x95` | `'(' 0x80 ':' 0xa5 '?' '"' '|' '*'` | exact current byte (0.419) |
| 12 | 0.008 | newline (0.01) | `'u' '_' 'd' '(' 'G' 'l' 0x95 "'"` | `'x' 'z' '?' 'y' '{' 0x9d 'n' '*'` | exact current byte (0.387) |
| 13 | 0.008 | vowel (0.006) | `0xe2 'k' 'l' 0x9d 'z' 'u' '=' 'P'` | `'x' 'c' 'f' '_' 'q' 0x80 0x85 'I'` | exact current byte (0.325) |
| 14 | 0.007 | newline (0.014) | `'p' 'm' '_' 'r' 'z' 'o' 'u' 'D'` | `0x80 't' '=' 'c' 0x99 'd' 0x85 '^'` | exact current byte (0.322) |
| 15 | 0.007 | capital (0.014) | `'-' 'q' 't' '_' 'g' 'a' ':' '`'` | `'b' 'p' 'u' 'B' 'R' 'S' 'X' '@'` | exact current byte (0.371) |
| 16 | 0.007 | vowel (0.021) | `'v' 'd' ':' 'u' 'o' 0x80 'D' 'K'` | `'r' 'l' 'h' '=' 'R' 'p' '~' '^'` | exact current byte (0.389) |

