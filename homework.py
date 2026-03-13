N = int(input())
null_str = " "
not_null_str = "0"
print(f"{null_str*(N-1)}*{null_str*(N-1)}")
for i in range(1,(N+1)):
    print(f"{null_str*(N-i)}"
          f"{not_null_str*i}"
          f"{not_null_str*(i-1)}"
          f"{null_str*(N-i)}")


N = int(input())
for i in range(N+1):
    if i!=0:
        if N%i==0:
            print(i, end=" ")
