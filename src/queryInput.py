query = str(input("Enter The query: "))


with open("testingRecordedConversation.txt",'a') as f:
    f.write(f"Query:\n{query}\n")

